# CCTV Video Analytics

Detects, tracks and counts people in video using **YOLOv8** and **ByteTrack**, with a line-crossing counter, dwell-time analytics and a web dashboard.

**Live demo:** https://huggingface.co/spaces/kanchandhole123/cctv-video-analytics
(Free CPU, may take a minute to wake up. Upload a clip under 30 seconds.)

![Dashboard](docs/dashboard.png)

## Features
- Person detection with YOLOv8 (pretrained, COCO)
- Multi-object tracking with ByteTrack (persistent IDs across frames)
- Line-crossing counter (DOWN / UP) with hysteresis to avoid jitter double-counts
- Dwell time per person and a dwell-time distribution
- Annotated output video with live counter
- Streamlit dashboard and Docker support

## Tech stack
Python, Ultralytics YOLOv8, ByteTrack, OpenCV, pandas, Streamlit, Docker, Gradio (Hugging Face demo)

## How it works
1. `src/track.py` runs YOLOv8 + ByteTrack and saves `tracked.mp4` and `tracks.csv`
2. `src/analytics.py` computes unique people, crossings and dwell time
3. `src/visualize.py` draws the counting line and live counter on the video
4. `app.py` wraps the three steps in a Streamlit dashboard

## Run locally
```bash
pip install -r requirements.txt
streamlit run app.py
```

## Run with Docker
```bash
docker build -t cctv-analytics .
docker run -p 8501:8501 cctv-analytics
```
Open http://localhost:8501

## Example result
On a 11-second street clip: 20 tracked people, 5 crossed down, 3 crossed up, average dwell 4.58 s.

## Limitations
- IDs can switch when people overlap or are occluded, so "unique people" can be higher than the real count. Very short tracks (under 1 s) are filtered out.
- Line crossing uses the bottom of the box, so it works best with a roughly frontal or top-down camera.
- The hosted demo runs on free CPU, so processing is slow.

## Future work
Re-identification across cameras, zone-based counting, heatmaps, fine-tuning on a custom dataset.