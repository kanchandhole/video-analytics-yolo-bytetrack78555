import argparse
import csv
from pathlib import Path

import cv2
from ultralytics import YOLO


def main(video_path, model_name, output_dir, conf):
    model = YOLO(model_name)  # first time auto-download

    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 25
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.release()

    out_dir = Path(output_dir)
    out_dir.mkdir(exist_ok=True)
    writer = cv2.VideoWriter(
        str(out_dir / "tracked.mp4"),
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps,
        (w, h),
    )

    csv_file = open(out_dir / "tracks.csv", "w", newline="")
    csv_writer = csv.writer(csv_file)
    csv_writer.writerow(["frame", "track_id", "class", "x1", "y1", "x2", "y2", "conf"])

    # classes=[0] means detect only "person". To detect vehicles, use [0, 2, 3, 5, 7].
    results = model.track(
        source=video_path,
        tracker="bytetrack.yaml",
        classes=[0],
        conf=conf,
        stream=True,
        persist=True,
        verbose=False,
    )

    for frame_idx, r in enumerate(results):
        frame = r.plot()  # Bounding boxes and tracking IDs will be drawn on the frame.
        writer.write(frame)

        if r.boxes.id is not None:
            for box, tid, cls, cf in zip(
                r.boxes.xyxy.tolist(),
                r.boxes.id.int().tolist(),
                r.boxes.cls.int().tolist(),
                r.boxes.conf.tolist(),
            ):
                x1, y1, x2, y2 = box
                csv_writer.writerow(
                    [frame_idx, tid, model.names[cls],
                     round(x1), round(y1), round(x2), round(y2), round(cf, 3)]
                )

    writer.release()
    csv_file.close()
    print(f"Done. Output: {out_dir}/tracked.mp4 aur tracks.csv")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--video", default="data/sample.mp4")
    p.add_argument("--model", default="yolov8n.pt")
    p.add_argument("--out", default="outputs")
    p.add_argument("--conf", type=float, default=0.3)
    a = p.parse_args()
    main(a.video, a.model, a.out, a.conf)