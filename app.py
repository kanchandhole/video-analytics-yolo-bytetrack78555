import re
import subprocess
import sys
from pathlib import Path

import imageio_ffmpeg
import pandas as pd
import streamlit as st

ROOT = Path(__file__).parent
RUN_DIR = ROOT / "outputs" / "app"

st.set_page_config(page_title="CCTV Video Analytics", layout="wide")
st.title("CCTV Video Analytics")
st.caption("YOLOv8 detection + ByteTrack tracking + line-crossing counter")

line_ratio = st.sidebar.slider("Counting line position (0 = top, 1 = bottom)", 0.1, 0.9, 0.5, 0.05)
uploaded = st.file_uploader("Upload a video", type=["mp4", "mov", "avi"])


def run(cmd):
    """Run a script with the same Python that runs Streamlit and return its output."""
    result = subprocess.run([sys.executable, *cmd], cwd=ROOT, capture_output=True, text=True)
    if result.returncode != 0:
        st.error(result.stderr[-1500:])
        st.stop()
    return result.stdout


if uploaded and st.button("Analyze"):
    RUN_DIR.mkdir(parents=True, exist_ok=True)
    video_path = ROOT / "data" / "uploaded.mp4"
    video_path.write_bytes(uploaded.getbuffer())

    with st.spinner("Detecting and tracking people (it took CPU par time)..."):
        run(["src/track.py", "--video", str(video_path), "--out", str(RUN_DIR)])
    with st.spinner("Computing analytics..."):
        run(["src/analytics.py", "--video", str(video_path),
             "--csv", str(RUN_DIR / "tracks.csv"), "--line", str(line_ratio), "--out", str(RUN_DIR)])
    with st.spinner("Drawing counted video..."):
        out = run(["src/visualize.py", "--video", str(video_path),
                   "--csv", str(RUN_DIR / "tracks.csv"), "--line", str(line_ratio),
                   "--out", str(RUN_DIR / "counted.mp4")])

    # Convert to H.264 so the browser can play it
    web_video = RUN_DIR / "counted_web.mp4"
    subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-i", str(RUN_DIR / "counted.mp4"),
                    "-vcodec", "libx264", "-pix_fmt", "yuv420p", str(web_video)],
                   capture_output=True)

    m = re.search(r"DOWN:\s*(\d+)\s*\|\s*UP:\s*(\d+)", out)
    down, up = (int(m.group(1)), int(m.group(2))) if m else (0, 0)
    dwell = pd.read_csv(RUN_DIR / "dwell.csv")

    st.session_state["result"] = {
        "video": web_video.read_bytes(), "down": down, "up": up, "dwell": dwell
    }

res = st.session_state.get("result")
if res:
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Unique people", len(res["dwell"]))
    c2.metric("Crossed DOWN", res["down"])
    c3.metric("Crossed UP", res["up"])
    c4.metric("Avg dwell (sec)", round(res["dwell"]["seconds"].mean(), 2))

    left, right = st.columns([2, 1])
    left.video(res["video"])
    hist = pd.cut(res["dwell"]["seconds"], bins=8).value_counts().sort_index()
    hist.index = hist.index.astype(str)
    right.subheader("Dwell time distribution")
    right.bar_chart(hist)
    st.download_button("Download dwell.csv", res["dwell"].to_csv(index=False), "dwell.csv")