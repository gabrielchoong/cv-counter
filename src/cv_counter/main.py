import sys
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import supervision as sv
from ultralytics import YOLO


def main(confidence_threshold: float = 0.70) -> None:

    if len(sys.argv) < 2:
        raise SystemExit(1)

    if not Path(sys.argv[1]).is_file():
        raise FileNotFoundError

    # 1. Read the image passed from the cli
    image = cv2.imread(Path(sys.argv[1]))

    if image is None:
        raise ValueError(f"Failed to decode image: {sys.argv[1]}")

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


if __name__ == "__main__":
    main()
