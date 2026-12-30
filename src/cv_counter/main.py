import sys
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import supervision as sv
from numpy.typing import NDArray
from ultralytics import YOLO


def process_video(filepath: Path, confidence_threshold: float = 0.70) -> None:
    video_info = sv.VideoInfo.from_video_path(str(filepath))
    model = YOLO("yolov8n.pt")

    # Created once outside the callback and reused on every frame
    line_zone = sv.LineZone(
        start=sv.Point(0, video_info.height // 2),
        end=sv.Point(video_info.width, video_info.height // 2),
    )
    box_annotator = sv.BoxAnnotator()
    label_annotator = sv.LabelAnnotator()
    line_annotator = sv.LineZoneAnnotator()

    # sv.process_video calls this once per frame and writes the returned frame to output.mp4
    def callback(frame: NDArray[np.uint8], index: int) -> NDArray[np.uint8]:
        result = model.track(
            frame, persist=True, tracker="bytetrack.yaml", verbose=False
        )[0]
        detections = sv.Detections.from_ultralytics(result)

        if detections.confidence is None or len(detections) == 0:
            return line_annotator.annotate(frame.copy(), line_zone)
        detections = detections[detections.confidence >= confidence_threshold]
        line_zone.trigger(detections)
        labels = [
            f"{class_name} {confidence:.2f}"
            for class_name, confidence in zip(
                detections["class_name"],
                detections.confidence,
            )
        ]
        annotated = box_annotator.annotate(
            scene=frame.copy(),
            detections=detections,
        )
        annotated = label_annotator.annotate(
            scene=annotated,
            detections=detections,
            labels=labels,
        )
        annotated = line_annotator.annotate(annotated, line_zone)
        return annotated

    sv.process_video(
        source_path=str(filepath),
        target_path="output.mp4",
        callback=callback,
        show_progress=True,
    )

    print(f"In: {line_zone.in_count}, Out: {line_zone.out_count}")


def process_image(filepath: Path, confidence_threshold: float = 0.70) -> None:

    # 1. Read the image passed from the cli
    image = cv2.imread(filepath)

    if image is None:
        raise ValueError(f"Failed to decode image: {filepath}")

    image = np.asarray(image, np.uint8)

    # 2. Run the model on the given image
    model = YOLO("yolov8n.pt")
    result = model(image, verbose=False)[0]
    detections = sv.Detections.from_ultralytics(result)

    if detections.confidence is None:
        print("Detection results corrupted.")
        return

    detections = detections[detections.confidence >= confidence_threshold]

    if len(detections) == 0:
        print("No objects detected, no output produced.")
        return

    labels = [
        f"{class_name} {confidence:.2f}"
        for class_name, confidence in zip(
            detections["class_name"],
            detections.confidence,
        )
    ]

    detections_count = Counter(detections["class_name"].tolist())

    print("Summary")
    print("=======")
    for name, count in detections_count.items():
        print(f"{name}: {count}")

    # 3. Draw the boxes onto the image and save it
    annotated = sv.BoxAnnotator().annotate(
        scene=image.copy(),
        detections=detections,
    )
    annotated = sv.LabelAnnotator().annotate(
        scene=annotated,
        detections=detections,
        labels=labels,
    )
    cv2.imwrite("output.png", annotated)


def main() -> None:

    if len(sys.argv) < 2:
        raise SystemExit(1)

    if not Path(sys.argv[1]).is_file():
        raise FileNotFoundError

    filepath = Path(sys.argv[1])
    extension = filepath.suffix.lower()

    image_formats = [".jpg", ".jpeg", ".png", ".webp"]
    video_formats = [".mp4", ".mov", ".avi", ".mkv", ".webm"]

    if extension in image_formats:
        process_image(filepath)
    elif extension in video_formats:
        process_video(filepath)
    else:
        raise ValueError(f"Unsupported file type: {filepath.suffix}")


if __name__ == "__main__":
    main()
