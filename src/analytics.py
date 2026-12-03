import argparse
from pathlib import Path

import cv2
import pandas as pd


def main(video, csv_path, line_y_ratio, out_dir):
    cap = cv2.VideoCapture(video)
    fps = cap.get(cv2.CAP_PROP_FPS) or 25
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.release()

    df = pd.read_csv(csv_path)
    if df.empty:
        print("tracks.csv khali hai, koi person detect nahi hua.")
        return

    # The person's "foot" point: the bottom-center of the bounding box (where the person's feet touch the ground).
    df["cx"] = (df["x1"] + df["x2"]) / 2
    df["cy"] = df["y2"]
    line_y = int(h * line_y_ratio)

    # Tracks shorter than 1 second are considered noise (flickering or false detections) and should be removed.
    min_frames = int(fps * 1.0)
    counts = df.groupby("track_id")["frame"].transform("count")
    df = df[counts >= min_frames]
    
    groups = df.groupby("track_id")

    # 1) Dwell time: How long each ID remains visible in the frame.
    dwell = pd.DataFrame({
        "first_frame": groups["frame"].min(),
        "last_frame": groups["frame"].max(),
    })
    dwell["seconds"] = ((dwell["last_frame"] - dwell["first_frame"]) / fps).round(2)

    # 2) Line crossing with hysteresis: a "dead zone" (margin) around the line
    margin = int(h * 0.02)  # 2% of video height (~38px for a 1920px video)
    down = up = 0
    for _, track in groups:
        track = track.sort_values("frame")
        last_side = None
        counted = False  # each track ID is counted at most once
        for cy in track["cy"]:
            if cy < line_y - margin:
                side = 0   # fully above the line
            elif cy > line_y + margin:
                side = 1   # fully below the line
            else:
                continue   # inside the dead zone, ignore this frame
            if last_side is not None and side != last_side and not counted:
                if side == 1:
                    down += 1  # moved from above to below
                else:
                    up += 1    # moved from below to above
                counted = True
            last_side = side

    out = Path(out_dir)
    out.mkdir(exist_ok=True)
    dwell.reset_index().to_csv(out / "dwell.csv", index=False)

    print(f"Video: {fps:.1f} FPS, height {h}px, line y = {line_y}px")
    print(f"Unique people: {df['track_id'].nunique()}")
    print(f"Crossed DOWN: {down} | Crossed UP: {up}")
    print(f"Average dwell time: {dwell['seconds'].mean():.2f} sec")
    print(f"Saved: {out / 'dwell.csv'}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--video", default="data/sample1.mp4")
    p.add_argument("--csv", default="outputs/tracks.csv")
    p.add_argument("--line", type=float, default=0.5, help="line position, 0 = top, 1 = bottom")
    p.add_argument("--out", default="outputs")
    a = p.parse_args()
    main(a.video, a.csv, a.line, a.out)