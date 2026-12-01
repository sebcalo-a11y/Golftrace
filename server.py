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
    selected = []
    for raw_index in np.asarray(kept).reshape(-1):
        index = int(raw_index)
        selected.append((centers[index], confidences[index], boxes[index][2], boxes[index][3]))
    return selected


def detect(frame, confidence_floor):
    height, width = frame.shape[:2]
    detections = detect_region(frame, confidence_floor)
    # A ball several metres away can be only a couple of pixels in a full
    # frame. Big background guesses must not prevent the zoomed scan: only a
    # confident, ball-sized box counts as evidence that the full-frame pass
    # has already found a useful target.
    compact = [confidence for _, confidence, box_w, box_h in detections
               if box_w * box_h <= width * height * 0.0015]
    if not compact or max(compact) < 0.55:
        # Overlapping tiles magnify distant balls and cover portrait, landscape,
        # and off-centre camera views. The full-frame pass above still handles
        # closer balls; the tile pass is the small-ball recovery path.
        tile_width = max(1, round(width * 0.55))
        tile_height = max(1, round(height * 0.55))
        x_starts = [0, width - tile_width]
        y_starts = [0, height - tile_height]
        for y in y_starts:
            for x in x_starts:
                tile = frame[y:min(height, y + tile_height), x:min(width, x + tile_width)]
                detections.extend(detect_region(tile, confidence_floor, x, y))
    if len(detections) < 2:
        return detections
    # Tiled scans overlap. Merge duplicate boxes from adjacent tiles before
    # temporal tracking so one ball cannot become several competing tracks.
    kept = []
    for candidate in sorted(detections, key=lambda item: item[1], reverse=True):
        (cx, cy), confidence, box_w, box_h = candidate
        box = (cx - box_w / 2, cy - box_h / 2, cx + box_w / 2, cy + box_h / 2)
        duplicate = False
        for other in kept:
            (ox, oy), _, ow, oh = other
            other_box = (ox - ow / 2, oy - oh / 2, ox + ow / 2, oy + oh / 2)
            iw = max(0.0, min(box[2], other_box[2]) - max(box[0], other_box[0]))
            ih = max(0.0, min(box[3], other_box[3]) - max(box[1], other_box[1]))
            intersection = iw * ih
            union = box_w * box_h + ow * oh - intersection
            if union > 0 and intersection / union > 0.45:
                duplicate = True
                break
        if not duplicate:
            kept.append(candidate)
    return kept


def bright_motion_candidates(frame, previous_gray):
    """Find compact bright objects moving anywhere in the image."""
    height, width = frame.shape[:2]
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    if previous_gray is None:
        return [], gray
    changed = cv2.absdiff(gray, previous_gray) > 12
    brightness_floor = max(145, min(215, int(np.percentile(hsv[:, :, 2], 98)) - 20))
    mask = ((hsv[:, :, 2] > brightness_floor) & (hsv[:, :, 1] < 140) & changed).astype(np.uint8)
    count, _, stats, centers = cv2.connectedComponentsWithStats(mask, 8)
    candidates = []
    max_dimension = max(16, min(60, round(float(np.hypot(width, height)) * 0.015)))
    max_area = round(250 * (max_dimension / 35) ** 2)
    for index in range(1, count):
        x, y, box_w, box_h, area = stats[index]
        aspect = box_w / max(1, box_h)
        if 2 <= area <= max_area and max(box_w, box_h) <= max_dimension and 0.3 <= aspect <= 3:
            candidates.append((float(centers[index][0]), float(centers[index][1]), int(area)))
    return candidates, gray


def select_ball_motion_track(candidate_frames, frame_width, frame_height, model_history=None):
    """Choose a sustained moving target, anchored to the ball model when possible."""
    tracks = []
    active = []
    for frame_index, candidates in enumerate(candidate_frames):
        used_tracks = set()
        used_candidates = set()
        pairs = []
        for track_index in active:
            path = tracks[track_index]
            last_frame, last = path[-1]
            gap = frame_index - last_frame
            if gap > 3:
                continue
            if len(path) > 1:
                prev_frame, prev = path[-2]
                steps = max(1, last_frame - prev_frame)
                vx, vy = (last[0] - prev[0]) / steps, (last[1] - prev[1]) / steps
            else:
                vx = vy = 0.0
            px, py = last[0] + vx * gap, last[1] + vy * gap
            for candidate_index, candidate in enumerate(candidates):
                distance = float(np.hypot(candidate[0] - px, candidate[1] - py))
                if distance <= 30 * gap + 8:
                    pairs.append((distance, track_index, candidate_index))
        for _, track_index, candidate_index in sorted(pairs):
            if track_index in used_tracks or candidate_index in used_candidates:
                continue
            tracks[track_index].append((frame_index, candidates[candidate_index]))
            used_tracks.add(track_index)
            used_candidates.add(candidate_index)
        for candidate_index, candidate in enumerate(candidates):
            if candidate_index not in used_candidates:
                tracks.append([(frame_index, candidate)])
                active.append(len(tracks) - 1)
        active = [index for index in active if frame_index - tracks[index][-1][0] <= 3]

    viable = []
    anchored = []
    diagonal = float(np.hypot(frame_width, frame_height))
    anchor_radius = max(30.0, diagonal * 0.025)
    for path in tracks:
        if len(path) < 8:
            continue
        start, end = path[0][1], path[-1][1]
        displacement = float(np.hypot(end[0] - start[0], end[1] - start[1]))
        if displacement < 30:
            continue
        elapsed = max(1, path[-1][0] - path[0][0])
        speeds = [float(np.hypot(b[1][0] - a[1][0], b[1][1] - a[1][1])) / max(1, b[0] - a[0])
                  for a, b in zip(path, path[1:])]
        if not speeds or float(np.median(speeds)) < 0.5 or float(np.median(speeds)) > 80:
            continue
        split = max(1, len(speeds) // 3)
        launch_speed = float(np.median(speeds[:split]))
        late_speed = float(np.median(speeds[-split:]))
        slowdown = max(0.0, min(5.0, launch_speed / (late_speed + 1.0) - 1.0))
        median_area = float(np.median([point[2] for _, point in path]))
        score = (len(path) + min(displacement / 40, 4)
                 + 8 * np.log1p(median_area) + 15 * slowdown)
        viable.append((score, path))
        if model_history:
            matches = []
            for frame_index, center, confidence in model_history:
                if confidence < 0.35:
                    continue
                nearby = [(float(np.hypot(point[0] - center[0], point[1] - center[1])),
                           abs(index - frame_index))
                          for index, point in path if abs(index - frame_index) <= 8]
                if nearby:
                    distance, frame_gap = min(nearby, key=lambda item: item[0] + item[1] * anchor_radius / 8)
                    if distance <= anchor_radius:
                        matches.append((distance + frame_gap * anchor_radius / 8, frame_index))
            if len({frame for _, frame in matches}) >= 2:
                anchor_distance, _ = min(matches)
                anchored.append((score + 1000 + min(100, len(matches) * 5) - anchor_distance, path))
    ranked = anchored if anchored else viable
    return max(ranked, key=lambda item: item[0])[1] if ranked else None


def extend_ball_motion_track(track, candidate_frames, frame_width, frame_height, model_anchors=None):
    """Continue the selected ball through small, slow detections near the arc."""
    if not track:
        return track
    extended = list(track)
    misses = 0
    for frame_index in range(extended[-1][0] + 1, len(candidate_frames)):
        if misses >= 8:
            break
        last_frame, last = extended[-1]
        gap = frame_index - last_frame
        if len(extended) > 1:
            prev_frame, prev = extended[-2]
            steps = max(1, last_frame - prev_frame)
            vx = (last[0] - prev[0]) / steps
            vy = (last[1] - prev[1]) / steps
        else:
            vx = vy = 0.0
        predicted_x, predicted_y = last[0] + vx * gap, last[1] + vy * gap
        nearby = []
        if model_anchors:
            diagonal = float(np.hypot(frame_width, frame_height))
            for anchor_frame, center, confidence in model_anchors:
                if anchor_frame != frame_index or confidence < 0.45:
                    continue
                distance = float(np.hypot(center[0] - predicted_x, center[1] - predicted_y))
                if distance <= max(30.0, diagonal * 0.045 * gap):
                    nearby.append((distance - confidence * 12, (center[0], center[1], 250)))
        for candidate in candidate_frames[frame_index]:
            x, y, _ = candidate
            distance = float(np.hypot(x - predicted_x, y - predicted_y))
            if distance <= 3 * gap + 14 and not nearby:
                nearby.append((distance, candidate))
        if nearby:
            _, candidate = min(nearby, key=lambda item: item[0])
            extended.append((frame_index, candidate))
            misses = 0
        else:
            misses += 1
    return extended


def extend_ball_motion_track_backward(track, candidate_frames, frame_width, frame_height, model_anchors=None):
    """Recover fast launch frames preceding the slower, clearly linked arc."""
    if len(track) < 6:
        return track
    fit = track[:min(12, len(track))]
    origin = fit[0][0]
    times = np.asarray([frame_index - origin for frame_index, _ in fit], dtype=float)
    x_fit = np.polyfit(times, [point[0] for _, point in fit], 2)
    y_fit = np.polyfit(times, [point[1] for _, point in fit], 2)
    recovered = []
    misses = 0
    for frame_index in range(track[0][0] - 1, max(-1, track[0][0] - 9), -1):
        gap = track[0][0] - frame_index
        if misses >= 2:
            break
        t = frame_index - origin
        predicted = (float(np.polyval(x_fit, t)), float(np.polyval(y_fit, t)))
        nearby = []
        if model_anchors:
            diagonal = float(np.hypot(frame_width, frame_height))
            for anchor_frame, center, confidence in model_anchors:
                if anchor_frame != frame_index or confidence < 0.45:
                    continue
                distance = float(np.hypot(center[0] - predicted[0], center[1] - predicted[1]))
                if distance <= max(30.0, diagonal * 0.045 * gap):
                    nearby.append((distance - confidence * 12, (center[0], center[1], 250)))
        for candidate in candidate_frames[frame_index]:
            x, y, area = candidate
            distance = float(np.hypot(x - predicted[0], y - predicted[1]))
            if distance <= 32 * gap and not nearby:
                nearby.append((distance, candidate))
        if not nearby:
            misses += 1
            continue
        _, candidate = min(nearby, key=lambda item: item[0])
        recovered.append((frame_index, candidate))
        misses = 0
    return sorted(recovered + track, key=lambda item: item[0])


def tee_ball_candidates(frame, frame_index, frame_width, frame_height):
    """Find round objects in the lower, central tee area of one frame."""
    x0, x1 = round(frame_width * 0.35), round(frame_width * 0.62)
    y0, y1 = round(frame_height * 0.52), round(frame_height * 0.72)
    roi = frame[y0:y1, x0:x1]
    gray = cv2.GaussianBlur(cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY), (5, 5), 1.5)
    circles = cv2.HoughCircles(
        gray, cv2.HOUGH_GRADIENT, dp=1.2, minDist=22,
        param1=100, param2=28, minRadius=12, maxRadius=30,
    )
    if circles is None:
        return []
    candidates = []
    for circle_x, circle_y, radius in circles[0]:
        x, y = float(circle_x + x0), float(circle_y + y0)
        if (frame_width * 0.40 <= x <= frame_width * 0.55
                and frame_height * 0.58 <= y <= frame_height * 0.68):
            candidates.append((frame_index, x, y, float(radius)))
    return candidates


def find_tee_ball(candidates, frame_width, frame_height, flight_start):
    """Choose a persistent stationary, round target before the ball flies."""
    clusters = []
    for frame_index, x, y, radius in candidates:
        if frame_index >= flight_start:
            continue
        cluster = min(
            clusters,
            key=lambda item: float(np.hypot(item["x"] - x, item["y"] - y)),
            default=None,
        )
        if cluster is None or float(np.hypot(cluster["x"] - x, cluster["y"] - y)) > 28:
            clusters.append({"x": x, "y": y, "hits": []})
            cluster = clusters[-1]
        cluster["hits"].append((frame_index, x, y))
        count = len(cluster["hits"])
        cluster["x"] = sum(hit[1] for hit in cluster["hits"]) / count
        cluster["y"] = sum(hit[2] for hit in cluster["hits"]) / count

    viable = [cluster for cluster in clusters if len(cluster["hits"]) >= 8]
    if not viable:
        return None
    best = max(viable, key=lambda item: len({hit[0] for hit in item["hits"]}))
    frames = sorted({hit[0] for hit in best["hits"]})
    return (best["x"], best["y"], frames[0], frames[-1], len(frames), set(frames))


def join_tee_and_flight(points, tee_ball, flight_track):
    """Keep the ball on its tee until impact, then bridge to visible flight."""
    x, y, first_seen, last_seen, tee_detections, detected_frames = tee_ball
    first_flight = flight_track[0][0]
    # The ball is stationary on the tee while the golfer addresses the shot.
    # Hough detections can be interrupted while the club passes in front of it.
    for frame_index in range(first_seen, last_seen + 1):
        points[frame_index] = (x, y, 0.99, frame_index not in detected_frames)
    for frame_index, (ball_x, ball_y, _) in flight_track:
        points[frame_index] = (ball_x, ball_y, 0.99, False)
    # Connect only the short, observed transition from the tee to the first
    # airborne detections. These points are marked estimated in the response.
    tee_end = last_seen
    if 0 < first_flight - tee_end <= 12:
        start = points[tee_end]
        end = points[first_flight]
        span = first_flight - tee_end
        for frame_index in range(tee_end + 1, first_flight):
            ratio = (frame_index - tee_end) / span
            points[frame_index] = (
                start[0] + (end[0] - start[0]) * ratio,
                start[1] + (end[1] - start[1]) * ratio,
                0.0,
                True,
            )
    return tee_detections


def choose_track(detections, history, frame_width, frame_height, frame_index):
    if not detections:
        return None
    frame_area = max(1.0, float(frame_width * frame_height))

    def candidate_score(detection):
        center, confidence = detection[:2]
        if len(detection) >= 4:
            box_w, box_h = detection[2:4]
            area_fraction = max(0.0, float(box_w * box_h) / frame_area)
            # The ball is a compact object; very large high-confidence boxes
            # are usually the golfer or range fixtures in this model's output.
            size_penalty = min(0.85, max(0.0, (np.sqrt(area_fraction) - 0.012) * 3.0))
            confidence = max(0.0, float(confidence) - size_penalty)
        return center, float(confidence)

    candidates = [candidate_score(detection) for detection in detections]
    previous = [item for item in history if item is not None]
    if not previous:
        return max(candidates, key=lambda item: item[1])

    # A ball can move hundreds of pixels between frames at impact. A compact,
    # high-confidence ball box is strong enough to reacquire globally instead
    # of being rejected by the position gate around the pre-swing location.
    compact_confident = [candidate_score(detection) for detection in detections
                         if len(detection) >= 4
                         and detection[2] * detection[3] <= frame_area * 0.0015
                         and detection[1] >= 0.65]
    if compact_confident:
        return max(compact_confident, key=lambda item: item[1])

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
    for center, confidence in candidates:
        distance = float(np.hypot(center[0] - predicted_x, center[1] - predicted_y))
        if distance <= radius:
            nearby.append((confidence - 0.45 * distance / max(radius, 1), center, confidence))
    if nearby:
        _, center, confidence = max(nearby, key=lambda item: item[0])
        return center, confidence
    return None


def fill_missing(points, max_gap=4):
    observed = [i for i, point in enumerate(points) if point is not None]
    if not observed:
        return None
    for left_index, right_index in zip(observed, observed[1:]):
        if right_index - left_index <= 1 or right_index - left_index > max_gap:
            continue
        left, right = points[left_index], points[right_index]
        span = right_index - left_index
        for index in range(left_index + 1, right_index):
            ratio = (index - left_index) / span
            x = left[0] + (right[0] - left[0]) * ratio
            y = left[1] + (right[1] - left[1]) * ratio
            points[index] = (x, y, 0.0, True)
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
        ball_model_anchors = []
        motion_candidates = []
        tee_candidates = []
        previous_gray = None
        frame_index = 0
        update_every = max(1, frame_count // 100)
        tracking_progress[job_id] = {"state": "scanning", "processed": 0, "total": frame_count, "detectedCount": 0, "trace": []}
        sensitivity = max(20, min(95, int(sensitivity)))
        # The model produces many weak background guesses. Keep the slider
        # useful while requiring stronger evidence even at maximum sensitivity.
        confidence_floor = 0.45 - sensitivity * 0.0021
        frame = first_frame
        while ok:
            if manual_rotation:
                if orientation == 90:
                    frame = cv2.rotate(frame, cv2.ROTATE_90_CLOCKWISE)
                elif orientation == 180:
                    frame = cv2.rotate(frame, cv2.ROTATE_180)
                elif orientation == 270:
                    frame = cv2.rotate(frame, cv2.ROTATE_90_COUNTERCLOCKWISE)
            blobs, previous_gray = bright_motion_candidates(frame, previous_gray)
            motion_candidates.append(blobs)
            # The ball is much larger while it is sitting on the tee. Collect
            # round-object candidates in the tee area so the air track can be
            # joined back to the start of the shot.
            if frame_index < max(1, round(frame_count * 0.7)):
                tee_candidates.extend(tee_ball_candidates(frame, frame_index, width, height))
            detections = detect(frame, confidence_floor)
            compact_limit = width * height * 0.0015
            ball_model_anchors.extend(
                (frame_index, center, confidence)
                for center, confidence, box_w, box_h in detections
                if box_w * box_h <= compact_limit and confidence >= max(confidence_floor, 0.45)
            )
            selected = choose_track(detections, history, width, height, frame_index)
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
                    "detectedCount": 0,
                    "trace": [],
                }
                await asyncio.sleep(0)
            ok, frame = capture.read()
        capture.release()
        ball_track = select_ball_motion_track(motion_candidates, width, height, ball_model_anchors)
        if ball_track:
            ball_track = extend_ball_motion_track_backward(
                ball_track, motion_candidates, width, height, ball_model_anchors
            )
            ball_track = extend_ball_motion_track(
                ball_track, motion_candidates, width, height, ball_model_anchors
            )
            points = [None] * frame_index
            for i, (x, y, _) in ball_track:
                points[i] = (x, y, 0.99, False)
            tee_ball = find_tee_ball(tee_candidates, width, height, ball_track[0][0])
            tee_detections = join_tee_and_flight(points, tee_ball, ball_track) if tee_ball else 0
            points = fill_missing(points, max_gap=8)
            sample = [{"x": round(point[0], 2), "y": round(point[1], 2), "t": i / fps}
                      for i, point in enumerate(points) if point is not None]
            tracking_progress[job_id] = {
                "state": "complete", "processed": frame_index, "total": frame_index,
                "detectedCount": len(ball_track) + tee_detections, "trace": sample,
            }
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
        detected_count = sum(1 for point in points if point is not None and not point[3])
        return {
            "width": width,
            "height": height,
            "fps": fps,
            "frameCount": frame_index,
            "detectedCount": detected_count,
            "points": [
                {"x": round(point[0], 2), "y": round(point[1], 2), "t": i / fps,
                 "confidence": round(point[2], 4), "estimated": point[3]}
                for i, point in enumerate(points) if point is not None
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
