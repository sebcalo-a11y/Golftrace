# Fairway — Ball Flight Studio

A golf ball flight tracker. Upload a clip and the detector scans every decoded video frame to find the ball and draw its path. Detections run on the server; the uploaded clip is held in a temporary file during processing and deleted when processing ends.

## Run it locally

Build and run the container locally with `docker build -t golftrace .` followed by `docker run --rm -p 10000:10000 golftrace`, then open `http://localhost:10000`.

## Deploy with Render

This repository includes a Dockerfile and a Render Blueprint (`render.yaml`). In Render, choose **New → Blueprint**, connect the `sebcalo-a11y/Golftrace` GitHub repository, and apply the `golftrace` web service. Render builds the Docker image and redeploys when changes are pushed to the connected branch. The image downloads the Apache-2.0 golf-ball ONNX model from Hugging Face during the build.

You can also create a **Web Service** manually and choose **Docker** as the runtime. The container serves the app and runs the frame-by-frame detector API.
