import cv2
import numpy as np
from ultralytics import YOLO
from tracker.sort import Sort
import time

# Load model
model = YOLO("yolov8n.pt")

# Initialize tracker
tracker = Sort()

# Video input
cap = cv2.VideoCapture("input/video.mp4")

# Get video properties
width = int(cap.get(3))
height = int(cap.get(4))
fps_input = int(cap.get(cv2.CAP_PROP_FPS))

# Output video writer
out = cv2.VideoWriter(
    "output/output.mp4",
    cv2.VideoWriter_fourcc(*"mp4v"),
    fps_input,
    (width, height)
)

counted_ids = set()
count = 0
prev_time = 0

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # YOLO detection
    results = model(frame)

    boxes = []

    for r in results:
        for box in r.boxes:
            x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
            conf = box.conf[0].cpu().numpy()

            if conf > 0.5:
                boxes.append([x1, y1, x2, y2, conf])

    boxes = np.array(boxes)

    # Tracking
    tracks = tracker.update(boxes)

    # Counting
    for track in tracks:
        x1, y1, x2, y2, track_id = track
        track_id = int(track_id)

        if track_id not in counted_ids:
            counted_ids.add(track_id)
            count += 1

        # Draw box
        cv2.rectangle(frame, (int(x1), int(y1)), (int(x2), int(y2)), (0,255,0), 2)
        cv2.putText(frame, f"ID {track_id}", (int(x1), int(y1)-10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,255,0), 2)

    # FPS calculation
    curr_time = time.time()
    fps = 1 / (curr_time - prev_time) if prev_time != 0 else 0
    prev_time = curr_time

    # Show count + FPS
    cv2.putText(frame, f"Count: {count}", (50,50),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0,0,255), 3)
    cv2.putText(frame, f"FPS: {fps:.2f}", (50,100),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (255,0,0), 2)

    # ✅ SAVE FRAME TO VIDEO
    out.write(frame)

    cv2.imshow("Box Counter", frame)

    if cv2.waitKey(1) & 0xFF == 27:
        break

cap.release()
out.release()  # important!
cv2.destroyAllWindows()