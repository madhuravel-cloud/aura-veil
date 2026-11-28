from pathlib import Path
import cv2
import numpy as np
from sklearn.model_selection import train_test_split
import tensorflow as tf
from tensorflow.keras import layers, models, mixed_precision
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input

mixed_precision.set_global_policy("mixed_float16")

DATA_DIR = Path("/content/local_cropped")
SAVE_PATH = "/content/drive/MyDrive/cnn_vanilla_rnn_mvp.keras"
SEQ_LEN = 10
IMG_SIZE = 224
BATCH_SIZE = 8
EPOCHS = 12
LR = 1e-4
VIDEO_EXTS = {".mp4", ".avi", ".mov", ".mkv", ".webm"}

face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)


def collect_videos(folder: Path):
    if not folder.exists():
        return []
    return sorted([p for p in folder.rglob("*") if p.is_file() and p.suffix.lower() in VIDEO_EXTS])


# Prefer real/fake if populated, otherwise fall back to youtube-real-mini / celeb-synthesis-mini
real_videos = next((v for d in [DATA_DIR / "real", DATA_DIR / "youtube-real-mini"] if (v := collect_videos(d))), [])
fake_videos = next((v for d in [DATA_DIR / "fake", DATA_DIR / "celeb-synthesis-mini"] if (v := collect_videos(d))), [])

print(f"Found videos -> Real: {len(real_videos)}, Fake: {len(fake_videos)}")
assert len(real_videos) > 0 and len(fake_videos) > 0, "Could not find video files in both real and fake folders."


def crop_and_resize(frame_bgr: np.ndarray, size: int = 224) -> np.ndarray:
    h, w, _ = frame_bgr.shape
    gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(48, 48))

    if len(faces) > 0:
        x, y, fw, fh = max(faces, key=lambda b: b[2] * b[3])
        pad_w, pad_h = int(fw * 0.25), int(fh * 0.25)
        x1, y1 = max(0, x - pad_w), max(0, y - pad_h)
        x2, y2 = min(w, x + fw + pad_w), min(h, y + fh + pad_h)
        crop = frame_bgr[y1:y2, x1:x2]
    else:
        side = min(h, w)
        y0, x0 = (h - side) // 2, (w - side) // 2
        crop = frame_bgr[y0 : y0 + side, x0 : x0 + side]

    rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
    resized = cv2.resize(rgb, (size, size), interpolation=cv2.INTER_AREA)
    return preprocess_input(resized.astype(np.float32))


def extract_clip_sequence(video_path: Path) -> np.ndarray | None:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return None

    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if total > 0:
        indices = np.linspace(0, total - 1, num=SEQ_LEN, dtype=int).tolist()
        grabbed = {}
        for idx in sorted(set(indices)):
            cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
            ok, frm = cap.read()
            if ok and frm is not None:
                grabbed[idx] = frm
        cap.release()
        if not grabbed:
            return None
        last_frm = next(iter(grabbed.values()))
        raw_frames = []
        for idx in indices:
            if idx in grabbed:
                last_frm = grabbed[idx]
            raw_frames.append(last_frm)
    else:
        all_frames = []
        while True:
            ok, frm = cap.read()
            if not ok:
                break
            all_frames.append(frm)
        cap.release()
        if not all_frames:
            return None
        indices = np.linspace(0, len(all_frames) - 1, num=SEQ_LEN, dtype=int).tolist()
        raw_frames = [all_frames[i] for i in indices]

    seq = np.stack([crop_and_resize(f, IMG_SIZE) for f in raw_frames], axis=0)
    return seq


# Pre-extract sequences into RAM (~200 clips * 10 * 224 * 224 * 3 float32 ≈ 1.1 GB, well within Colab's 12.7 GB RAM)
X_list, y_list = [], []
for label, vid_list in [(0, real_videos), (1, fake_videos)]:
    for i, vp in enumerate(vid_list, 1):
        seq = extract_clip_sequence(vp)
        if seq is not None:
            X_list.append(seq)
            y_list.append(label)
        if i % 25 == 0 or i == len(vid_list):
            tag = "Real" if label == 0 else "Fake"
            print(f"[{tag}] Processed {i}/{len(vid_list)} videos")

X = np.array(X_list, dtype=np.float32)
y = np.array(y_list, dtype=np.float32)
print(f"Dataset tensor ready: X={X.shape}, y={y.shape}")

X_train, X_val, y_train, y_val = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

train_ds = (
    tf.data.Dataset.from_tensor_slices((X_train, y_train))
    .shuffle(len(X_train), seed=42)
    .batch(BATCH_SIZE)
    .prefetch(tf.data.AUTOTUNE)
)
val_ds = (
    tf.data.Dataset.from_tensor_slices((X_val, y_val))
    .batch(BATCH_SIZE)
    .prefetch(tf.data.AUTOTUNE)
)


def build_cnn_vanilla_rnn():
    backbone = MobileNetV2(
        weights="imagenet",
        include_top=False,
        pooling="avg",
        input_shape=(IMG_SIZE, IMG_SIZE, 3),
    )
    backbone.trainable = False

    inputs = layers.Input(shape=(SEQ_LEN, IMG_SIZE, IMG_SIZE, 3))
    x = layers.TimeDistributed(backbone)(inputs)
    x = layers.SimpleRNN(128, activation="tanh")(x)
    x = layers.Dropout(0.3)(x)
    outputs = layers.Dense(1, activation="sigmoid", dtype="float32")(x)

    return models.Model(inputs, outputs)


model = build_cnn_vanilla_rnn()
model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=LR, clipnorm=1.0),
    loss="binary_crossentropy",
    metrics=["accuracy"],
)

checkpoint = tf.keras.callbacks.ModelCheckpoint(
    SAVE_PATH,
    monitor="val_accuracy",
    save_best_only=True,
    mode="max",
    verbose=1,
)

history = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=EPOCHS,
    callbacks=[checkpoint],
)

best_acc = max(history.history["val_accuracy"]) * 100
print(f"Done. Best Val Acc: {best_acc:.2f}% | Saved to {SAVE_PATH}")