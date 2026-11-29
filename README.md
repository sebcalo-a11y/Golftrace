# Fairway — Ball Flight Studio

A browser based golf ball flight tracker. Upload a clip, click the ball to set its starting point, then play the video to trace its path. Video processing happens in your browser; the video file is not uploaded.

## Run it locally

Open `index.html` in a modern browser, or serve the repository folder with any static file server.

## Deploy with Render

This repository includes a Dockerfile and a Render Blueprint (`render.yaml`). In Render, choose **New → Blueprint**, connect the `sebcalo-a11y/Golftrace` GitHub repository, and apply the `golftrace` web service. Render builds the Docker image and redeploys when changes are pushed to the connected branch.

You can also create a **Web Service** manually and choose **Docker** as the runtime. The included Dockerfile serves the app with Nginx on port 80.
