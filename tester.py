from pathlib import Path
import cv2
import numpy as np
import tensorflow as tf
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input

SEQ_LEN = 10
IMG_SIZE = 224

model = tf.keras.models.load_model(r"C:\Users\user\Downloads\cnn_vanilla_rnn_mvp.keras")
face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)


def crop_face(frame_bgr: np.ndarray) -> np.ndarray:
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
    resized = cv2.resize(rgb, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_AREA)
    return preprocess_input(resized.astype(np.float32))


def predict_video(video_path: str | Path) -> dict:
    cap = cv2.VideoCapture(str(video_path))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    indices = np.linspace(0, max(0, total - 1), num=SEQ_LEN, dtype=int).tolist()

    frames = []
    last_valid = None
    for idx in indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ok, frm = cap.read()
        if ok and frm is not None:
            last_valid = frm
        if last_valid is not None:
            frames.append(crop_face(last_valid))
    cap.release()

    if not frames:
        return {"error": "Could not read frames from video"}

    while len(frames) < SEQ_LEN:
        frames.append(frames[-1])

    batch = np.expand_dims(np.stack(frames[:SEQ_LEN], axis=0), axis=0)
    fake_prob = float(model.predict(batch, verbose=0)[0][0])
    is_fake = fake_prob >= 0.5

    return {
        "verdict": "FAKE" if is_fake else "REAL",
        "fake_probability": round(fake_prob * 100, 2),
        "confidence": round((fake_prob if is_fake else 1.0 - fake_prob) * 100, 2),
    }
x=predict_video(r"C:\Users\user\Downloads\deepfake dataset\Celeb-real\id0_0001.mp4")
print(x)