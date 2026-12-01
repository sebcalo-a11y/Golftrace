# Fairway

Fairway is a free golf ball flight tracker for Windows and Mac. It scans every decoded frame of a video and draws the detected ball path in red. Video processing runs on the user's computer; clips are not uploaded.

## What it includes

- Automatic full-frame and zoomed golf-ball searches on every decoded video frame, with detections linked into one flight path.
- A continuous path, with interpolated points where the detector misses the ball.
- A desktop interface for Windows x64, Mac Intel, and Apple Silicon.
- No accounts, subscriptions, analytics, or cloud video processing.

Detection can still miss a ball that is extremely small, heavily blurred, hidden, or outside the frame. No automatic tracker can recover a ball while it is not visible. The app reports detections and estimated gaps separately.

## Run from source

Python 3.11 is recommended. Install the project dependencies and launch the local desktop window:

```sh
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
python -m pip install -r requirements-desktop.txt
python desktop_app.py
```

The app starts a local-only tracking service on `127.0.0.1` while its window is open. Uploaded clips are kept in a temporary file during analysis and deleted afterwards.

## Build downloads

The GitHub Actions workflow builds Windows x64, Mac Intel, and Apple Silicon packages when a version tag is pushed. To publish a release, push a tag such as `v0.1.0`; the workflow attaches the downloadable ZIP files to that GitHub Release. Builds are unsigned, so Windows or macOS may show a first-run security prompt.

## Website

The public product website is in `website/`. It is a static Cloudflare Pages site with no build step. Connect this GitHub repository to Cloudflare Pages, use the repository root, leave the build command empty, and set the output directory to `website` (also described in `wrangler.toml`).

## Model

The bundled ONNX detector is [Golf Ball Tracker for Mobile Phone Camera](https://huggingface.co/notjulietxd/golf-ball-tracker), by ML Intern, licensed Apache-2.0. Its license is included at `models/LICENSE.txt`. The model card reports 81.2% mAP50 on its test set and notes that distant balls and strong motion blur can reduce accuracy.
