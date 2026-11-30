import os
import sys
import tempfile
import asyncio
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse

ROOT = Path(getattr(sys, "_MEIPASS", Path(__file__).parent))
MODEL_PATH = ROOT / "models" / "best.onnx"
MODEL_SIZE = 640
MAX_UPLOAD_BYTES = 250 * 1024 * 1024

app = FastAPI(title="Fairway Ball Tracker")
session = None
tracking_progress = {}


@app.on_event("startup")
def load_model():
    global session
    providers = ["CPUExecutionProvider"]
    session = ort.InferenceSession(str(MODEL_PATH), providers=providers)


@app.get("/")
def index():
    return FileResponse(ROOT / "index.html")


@app.get("/health")
def health():
    return {"ready": session is not None}


@app.get("/api/track/progress/{job_id}")
def track_progress(job_id: str):
    return tracking_progress.get(job_id, {"state": "waiting", "processed": 0, "total": 0, "detectedCount": 0, "trace": []})


def detect_region(frame, confidence_floor, origin_x=0, origin_y=0):
    height, width = frame.shape[:2]
    scale = min(MODEL_SIZE / width, MODEL_SIZE / height)
    resized_w, resized_h = round(width * scale), round(height * scale)
    resized = cv2.resize(frame, (resized_w, resized_h), interpolation=cv2.INTER_LINEAR)
    left = (MODEL_SIZE - resized_w) // 2
    top = (MODEL_SIZE - resized_h) // 2
    input_image = np.full((MODEL_SIZE, MODEL_SIZE, 3), 114, dtype=np.uint8)
    input_image[top:top + resized_h, left:left + resized_w] = resized
    rgb = cv2.cvtColor(input_image, cv2.COLOR_BGR2RGB)
    tensor = np.transpose(rgb.astype(np.float32) / 255.0, (2, 0, 1))[None, ...]
    input_name = session.get_inputs()[0].name
    raw = session.run(None, {input_name: tensor})[0]
    pred = np.squeeze(raw)
    if pred.ndim != 2:
        return []
    if pred.shape[0] < pred.shape[1]:
        pred = pred.T
    if pred.shape[1] < 5:
        return []

    # This ONNX model exports xywh normalized to 0..1, unlike the pixel
    # coordinates used by many YOLO exports. Convert them to model pixels
    # before undoing letterboxing and mapping detections back to the frame.
    coordinate_scale = MODEL_SIZE if np.nanmax(np.abs(pred[:, :4])) <= 2.0 else 1.0

    scores = pred[:, 4:].max(axis=1)
    candidates = np.flatnonzero(scores >= confidence_floor)
    if len(candidates) == 0:
        return []

    boxes, confidences, centers = [], [], []
    for index in candidates:
        cx, cy, box_w, box_h = pred[index, :4] * coordinate_scale
        x1 = (cx - box_w / 2 - left) / scale
        y1 = (cy - box_h / 2 - top) / scale
        x2 = (cx + box_w / 2 - left) / scale
        y2 = (cy + box_h / 2 - top) / scale
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(width, x2), min(height, y2)
        if x2 <= x1 or y2 <= y1:
            continue
        boxes.append([float(x1), float(y1), float(x2 - x1), float(y2 - y1)])
        confidences.append(float(scores[index]))
        centers.append(((x1 + x2) / 2 + origin_x, (y1 + y2) / 2 + origin_y))

    if not boxes:
        return []
    kept = cv2.dnn.NMSBoxes(boxes, confidences, confidence_floor, 0.45)
    return [(centers[int(i)], confidences[int(i)]) for i in np.asarray(kept).reshape(-1)]


def detect(frame, confidence_floor):
    height, width = frame.shape[:2]
    detections = detect_region(frame, confidence_floor)
    # A ball several metres away can be only a couple of pixels in a full
    # frame. If the full-frame detector is unsure, scan overlapping zoomed
    # crops so the ball occupies more of the model's 640x640 input.
    if not detections or max(confidence for _, confidence in detections) < 0.45:
        # Small tiles magnify a ball that would otherwise disappear during
        # resizing. Four positions on each axis keep the entire frame covered.
        tile_width = max(1, round(width * 0.28))
        tile_height = max(1, round(height * 0.28))
        x_starts = [round(i * (width - tile_width) / 3) for i in range(4)]
        y_starts = [round(i * (height - tile_height) / 3) for i in range(4)]
        for y in y_starts:
            for x in x_starts:
                tile = frame[y:min(height, y + tile_height), x:min(width, x + tile_width)]
                detections.extend(detect_region(tile, confidence_floor, x, y))
    return detections


def choose_track(detections, history, frame_width, frame_height, frame_index):
    if not detections:
        return None
    previous = [item for item in history if item is not None]
    if not previous:
        return max(detections, key=lambda item: item[1])

    last_index, last_center, _ = previous[-1]
    predicted_x, predicted_y = last_center
    speed = 0.0
    if len(previous) > 1:
        prev_index, prev_center, _ = previous[-2]
        steps = max(1, last_index - prev_index)
        vx = (last_center[0] - prev_center[0]) / steps
        vy = (last_center[1] - prev_center[1]) / steps
        speed = min(float(np.hypot(vx, vy)), np.hypot(frame_width, frame_height) * 0.3)
        gap = frame_index - last_index
        predicted_x += vx * gap
        predicted_y += vy * gap

    diagonal = float(np.hypot(frame_width, frame_height))
    radius = min(diagonal * 0.35, max(36.0, diagonal * 0.08 + speed * max(1, frame_index - last_index)))
    nearby = []
    for center, confidence in detections:
        distance = float(np.hypot(center[0] - predicted_x, center[1] - predicted_y))
        if distance <= radius:
            nearby.append((confidence - 0.45 * distance / max(radius, 1), center, confidence))
    if nearby:
        _, center, confidence = max(nearby, key=lambda item: item[0])
        return center, confidence
    return max(detections, key=lambda item: item[1])


def fill_missing(points):
    observed = [i for i, point in enumerate(points) if point is not None]
    if not observed:
        return None
    for frame_index in range(observed[0]):
        points[frame_index] = (points[observed[0]][0], points[observed[0]][1], 0.0, True)
    for left_index, right_index in zip(observed, observed[1:]):
        if right_index - left_index <= 1:
            continue
        left, right = points[left_index], points[right_index]
        span = right_index - left_index
        for index in range(left_index + 1, right_index):
            ratio = (index - left_index) / span
            x = left[0] + (right[0] - left[0]) * ratio
            y = left[1] + (right[1] - left[1]) * ratio
            points[index] = (x, y, 0.0, True)
    last = observed[-1]
    if len(observed) > 1:
        before = observed[-2]
        span = max(1, last - before)
        vx = (points[last][0] - points[before][0]) / span
        vy = (points[last][1] - points[before][1]) / span
    else:
        vx = vy = 0.0
    for index in range(last + 1, len(points)):
        gap = index - last
        points[index] = (points[last][0] + vx * gap, points[last][1] + vy * gap, 0.0, True)
    return points


@app.post("/api/track")
async def track_video(video: UploadFile = File(...), sensitivity: int = Form(95), job_id: str = Form(...)):
    suffix = Path(video.filename or "video.mp4").suffix or ".mp4"
    temp_path = None
    try:
        with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as temp_file:
            temp_path = temp_file.name
            total = 0
            while chunk := await video.read(1024 * 1024):
                total += len(chunk)
                if total > MAX_UPLOAD_BYTES:
                    raise HTTPException(status_code=413, detail="Video is larger than 250 MB.")
                temp_file.write(chunk)

        capture = cv2.VideoCapture(temp_path)
        if not capture.isOpened():
            raise HTTPException(status_code=422, detail="Could not read this video format.")
        raw_width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
        raw_height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
        orientation = 0
        orientation_meta = getattr(cv2, "CAP_PROP_ORIENTATION_META", None)
        if orientation_meta is not None:
            try:
                orientation = int(round(capture.get(orientation_meta))) % 360
            except (cv2.error, TypeError, ValueError):
                orientation = 0
        orientation_auto = getattr(cv2, "CAP_PROP_ORIENTATION_AUTO", None)
        if orientation_auto is not None and orientation in (90, 180, 270):
            try:
                capture.set(orientation_auto, 1)
            except cv2.error:
                pass
        ok, first_frame = capture.read()
        if not ok:
            capture.release()
            raise HTTPException(status_code=422, detail="No frames could be decoded from this video.")
        first_height, first_width = first_frame.shape[:2]
        # Some OpenCV backends expose the rotation metadata but do not apply it
        # automatically. Rotate those frames once before giving them to YOLO.
        manual_rotation = orientation in (90, 180, 270) and (
            first_width == raw_width and first_height == raw_height
            and (raw_width != raw_height)
        )
        fps = capture.get(cv2.CAP_PROP_FPS) or 30.0
        width, height = first_width, first_height
        if manual_rotation and orientation in (90, 270):
            width, height = first_height, first_width
        frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        points = []
        history = []
        frame_index = 0
        update_every = max(1, frame_count // 100)
        tracking_progress[job_id] = {"state": "scanning", "processed": 0, "total": frame_count, "detectedCount": 0, "trace": []}
        sensitivity = max(20, min(95, int(sensitivity)))
        confidence_floor = 0.15 - sensitivity * 0.00105
        frame = first_frame
        while ok:
            if manual_rotation:
                if orientation == 90:
                    frame = cv2.rotate(frame, cv2.ROTATE_90_CLOCKWISE)
                elif orientation == 180:
                    frame = cv2.rotate(frame, cv2.ROTATE_180)
                elif orientation == 270:
                    frame = cv2.rotate(frame, cv2.ROTATE_90_COUNTERCLOCKWISE)
            selected = choose_track(detect(frame, confidence_floor), history, width, height, frame_index)
            if selected:
                (x, y), confidence = selected
                points.append((float(x), float(y), float(confidence), False))
                history.append((frame_index, (float(x), float(y)), float(confidence)))
            else:
                points.append(None)
            frame_index += 1
            if frame_index % update_every == 0:
                sample_step = max(1, (len(history) + 239) // 240)
                sample = history[::sample_step]
                if history and (not sample or sample[-1] != history[-1]):
                    sample.append(history[-1])
                tracking_progress[job_id] = {
                    "state": "scanning",
                    "processed": frame_index,
                    "total": frame_count,
                    "detectedCount": len(history),
                    "trace": [{"x": round(x, 2), "y": round(y, 2), "t": i / fps} for i, (x, y), _ in sample],
                }
                await asyncio.sleep(0)
            ok, frame = capture.read()
        capture.release()
        progress = tracking_progress.get(job_id, {})
        progress.update({"state": "complete", "processed": frame_index, "total": frame_index})
        tracking_progress[job_id] = progress
        if not points:
            raise HTTPException(status_code=422, detail="No frames could be decoded from this video.")
        if not any(point is not None for point in points):
            raise HTTPException(
                status_code=422,
                detail="The detector could not find the golf ball in this clip. Try a clear, well-lit video with the ball visible after impact.",
            )
        points = fill_missing(points)
        detected_count = sum(1 for point in points if not point[3])
        return {
            "width": width,
            "height": height,
            "fps": fps,
            "frameCount": frame_index,
            "detectedCount": detected_count,
            "points": [
                {"x": round(point[0], 2), "y": round(point[1], 2), "t": i / fps,
                 "confidence": round(point[2], 4), "estimated": point[3]}
                for i, point in enumerate(points)
            ],
        }
    except HTTPException as exc:
        if job_id:
            tracking_progress[job_id] = {"state": "failed", "message": exc.detail}
        raise
    except Exception as exc:
        if job_id:
            tracking_progress[job_id] = {"state": "failed", "message": str(exc)}
        raise HTTPException(status_code=500, detail=f"Tracking failed: {exc}") from exc
    finally:
        await video.close()
        if temp_path and os.path.exists(temp_path):
            os.remove(temp_path)
