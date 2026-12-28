import sys
from pathlib import Path

import cv2
import numpy as np
import supervision as sv


def main() -> None:

    if len(sys.argv) < 2:
        raise SystemExit(1)

    if not Path(sys.argv[1]).is_file():
        raise FileNotFoundError

    # 1. Read the image passed from the cli
    image = cv2.imread(Path(sys.argv[1]))

    if image is None:
        raise ValueError(f"Failed to decode image: {sys.argv[1]}")

    image = np.asarray(image, np.uint8)

    # 2. Define two fake bounding boxes: [x1, y1, x2, y2]
    detections = sv.Detections(
        xyxy=np.array([[50, 60, 250, 260], [320, 140, 540, 380]]),
        class_id=np.array([0, 1]),
    )

    # 3. Draw the boxes onto the image and save it
    annotated = sv.BoxAnnotator().annotate(scene=image.copy(), detections=detections)
    annotated = sv.LabelAnnotator().annotate(
        scene=annotated, detections=detections, labels=["object_1", "object_2"]
    )
    cv2.imwrite("output.png", annotated)


if __name__ == "__main__":
    main()
