import argparse
from pathlib import Path

import cv2
import pandas as pd


def main(video, csv_path, line_ratio, out_path, min_seconds):
    cap = cv2.VideoCapture(video)
    fps = cap.get(cv2.CAP_PROP_FPS) or 25
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    line_y = int(h * line_ratio)

    df = pd.read_csv(csv_path)
    # Drop very short tracks (flicker / false detections), same filter as analytics.py
    min_frames = int(fps * min_seconds)
    counts = df.groupby("track_id")["frame"].transform("count")
    df = df[counts >= min_frames]
    by_frame = {f: g for f, g in df.groupby("frame")}

    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(out_path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))

    margin = int(h * 0.02)  # dead zone around the line, same as in analytics.py
    last_side = {}  # which side of the line each ID was last on (0 = above, 1 = below)
    counted = set()  # IDs that have already been counted once
    down = up = 0
    frame_idx = 0

    while True:
        ok, frame = cap.read()
        if not ok:
            break

        if frame_idx in by_frame:
            for row in by_frame[frame_idx].itertuples():
                x1, y1, x2, y2 = int(row.x1), int(row.y1), int(row.x2), int(row.y2)

                # Use the bottom of the box (feet) to decide which side of the line
                if y2 < line_y - margin:
                    side = 0  # fully above the line
                elif y2 > line_y + margin:
                    side = 1  # fully below the line
                else:
                    side = None  # inside the dead zone, ignore this frame

                if side is not None:
                    prev = last_side.get(row.track_id)
                    # Count only if the side changed and this ID was not counted before
                    if prev is not None and side != prev and row.track_id not in counted:
                        if side == 1:
                            down += 1  # moved from above to below
                        else:
                            up += 1    # moved from below to above
                        counted.add(row.track_id)
                    last_side[row.track_id] = side

                # Draw the box and ID
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 3)
                cv2.putText(frame, f"ID {row.track_id}", (x1, max(y1 - 10, 30)),
                            cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 0), 3)

        # Draw the counting line and the live counter
        cv2.line(frame, (0, line_y), (w, line_y), (0, 0, 255), 4)
        cv2.putText(frame, f"DOWN: {down}   UP: {up}", (30, 80),
                    cv2.FONT_HERSHEY_SIMPLEX, 2, (0, 255, 255), 5)

        writer.write(frame)
        frame_idx += 1

    cap.release()
    writer.release()
    print(f"Saved: {out_path} | DOWN: {down} | UP: {up}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--video", default="data/sample1.mp4")
    p.add_argument("--csv", default="outputs/tracks.csv")
    p.add_argument("--line", type=float, default=0.5)
    p.add_argument("--out", default="outputs/counted.mp4")
    p.add_argument("--min-seconds", type=float, default=1.0)
    a = p.parse_args()
    main(a.video, a.csv, a.line, a.out, a.min_seconds)