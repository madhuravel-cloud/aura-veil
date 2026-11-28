import hashlib
import hmac
import json
import os
import secrets
import tempfile
import threading
import time
import webbrowser
from datetime import datetime, timezone
from pathlib import Path

os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

import cv2
import numpy as np
import tensorflow as tf
import uvicorn
from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import HTMLResponse, Response
from starlette.concurrency import run_in_threadpool

SEQ_LEN = 10
IMG_SIZE = 224
BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "cnn_vanilla_rnn_mvp.keras"
INDEX_PATH = BASE_DIR / "index.html"
KEY_PATH = BASE_DIR / ".aura_secret.key"

if not MODEL_PATH.exists():
    raise FileNotFoundError(f"Model file not found at {MODEL_PATH}")

if KEY_PATH.exists():
    SIGNING_KEY = KEY_PATH.read_bytes()
else:
    SIGNING_KEY = secrets.token_bytes(32)
    KEY_PATH.write_bytes(SIGNING_KEY)

model = tf.keras.models.load_model(str(MODEL_PATH), compile=False)
predict_lock = threading.Lock()
face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)

app = FastAPI(title="Aura Shield")


@app.middleware("http")
async def cors_headers(request: Request, call_next):
    if request.method == "OPTIONS":
        response = Response(status_code=204)
    else:
        response = await call_next(request)
    response.headers["Access-Control-Allow-Origin"] = "*"
    response.headers["Access-Control-Allow-Methods"] = "GET, POST, OPTIONS"
    response.headers["Access-Control-Allow-Headers"] = "*"
    response.headers["Access-Control-Allow-Private-Network"] = "true"
    return response


def crop_face(frame_bgr: np.ndarray) -> np.ndarray:
    h, w, _ = frame_bgr.shape
    gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(
        gray, scaleFactor=1.1, minNeighbors=5, minSize=(48, 48)
    )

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
    return (resized.astype(np.float32) / 127.5) - 1.0


def run_inference(video_path: Path) -> dict:
    start = time.perf_counter()
    cap = cv2.VideoCapture(str(video_path))
    frames = []

    try:
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if total > 0:
            indices = np.linspace(0, total - 1, num=SEQ_LEN, dtype=int).tolist()
            last_valid = None
            for idx in indices:
                cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
                ok, frm = cap.read()
                if ok and frm is not None:
                    last_valid = frm
                if last_valid is not None:
                    frames.append(crop_face(last_valid))
        else:
            raw_frames = []
            while len(raw_frames) < 300:
                ok, frm = cap.read()
                if not ok or frm is None:
                    break
                raw_frames.append(frm)
            if raw_frames:
                pick = np.linspace(0, len(raw_frames) - 1, num=SEQ_LEN, dtype=int).tolist()
                frames = [crop_face(raw_frames[i]) for i in pick]
    finally:
        cap.release()

    if not frames:
        raise ValueError("Could not decode frames from uploaded video.")

    while len(frames) < SEQ_LEN:
        frames.append(frames[-1])

    batch = np.expand_dims(np.stack(frames[:SEQ_LEN], axis=0), axis=0)
    with predict_lock:
        fake_prob = float(model.predict(batch, verbose=0)[0][0])

    elapsed_ms = round((time.perf_counter() - start) * 1000)
    is_fake = fake_prob >= 0.5
    real_pct = round((1.0 - fake_prob) * 100, 2)
    fake_pct = round(fake_prob * 100, 2)

    return {
        "verdict": "FAKE" if is_fake else "REAL",
        "real_probability": real_pct,
        "fake_probability": fake_pct,
        "confidence": fake_pct if is_fake else real_pct,
        "frames_analyzed": SEQ_LEN,
        "latency_ms": elapsed_ms,
    }


def sign_manifest(payload: dict) -> str:
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    return hmac.new(SIGNING_KEY, canonical, hashlib.sha256).hexdigest()


@app.get("/api/health")
def health_check():
    return {"status": "ok", "model": MODEL_PATH.name}


@app.get("/", response_class=HTMLResponse)
def serve_ui():
    return INDEX_PATH.read_text(encoding="utf-8")


@app.post("/api/detect")
async def detect_video(file: UploadFile = File(...)):
    data = await file.read()
    if not data:
        raise HTTPException(status_code=400, detail="Empty video uploaded.")

    suffix = Path(file.filename or "clip.mp4").suffix or ".mp4"
    tmp_path = None
    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
            tmp.write(data)
            tmp_path = Path(tmp.name)

        result = await run_in_threadpool(run_inference, tmp_path)
        result["filename"] = file.filename
        return result
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    finally:
        if tmp_path is not None:
            tmp_path.unlink(missing_ok=True)


@app.post("/api/sign")
async def sign_media(
    file: UploadFile = File(...),
    creator: str = Form("Madhuravel T"),
):
    data = await file.read()
    if not data:
        raise HTTPException(status_code=400, detail="Empty file uploaded.")

    sha256_hex = hashlib.sha256(data).hexdigest()
    claim = {
        "spec": "Aura-C2PA-Provenance-v1",
        "claim_id": f"urn:uuid:{secrets.token_hex(16)}",
        "creator": creator.strip() or "Madhuravel T",
        "filename": file.filename,
        "size_bytes": len(data),
        "sha256": sha256_hex,
        "signed_at": datetime.now(timezone.utc).isoformat(),
        "assertions": ["c2pa.created", "aura.camera.capture"],
    }
    return {
        "claim": claim,
        "signature": sign_manifest(claim),
    }


@app.post("/api/verify")
async def verify_media(
    file: UploadFile = File(...),
    receipt: UploadFile = File(...),
):
    media_bytes = await file.read()
    try:
        manifest = json.loads((await receipt.read()).decode("utf-8"))
        claim = manifest["claim"]
        signature = manifest["signature"]
    except Exception:
        raise HTTPException(status_code=400, detail="Invalid .aura.json receipt format.")

    expected_sig = sign_manifest(claim)
    sig_valid = hmac.compare_digest(expected_sig, signature)
    actual_hash = hashlib.sha256(media_bytes).hexdigest()
    hash_valid = hmac.compare_digest(actual_hash, claim.get("sha256", ""))

    return {
        "authentic": sig_valid and hash_valid,
        "signature_valid": sig_valid,
        "hash_matched": hash_valid,
        "creator": claim.get("creator"),
        "signed_at": claim.get("signed_at"),
        "expected_sha256": claim.get("sha256"),
        "actual_sha256": actual_hash,
    }


if __name__ == "__main__":
    threading.Timer(1.5, lambda: webbrowser.open("http://127.0.0.1:8000")).start()
    uvicorn.run(app, host="127.0.0.1", port=8000)