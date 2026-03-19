import cv2
import numpy as np
import time
from ultralytics import YOLO

# load YOLOv8 model
model = YOLO("yolov8n.pt")

video_path = "input_video.mp4"
cap = cv2.VideoCapture(video_path)

if not cap.isOpened():
    print("Error: Could not open video")
    exit()

# video properties
width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
fps = int(cap.get(cv2.CAP_PROP_FPS))

# resize if too large
max_width = 1280
if width > max_width:
    scale = max_width / width
    width = max_width
    height = int(height * scale)

# output setup
out = cv2.VideoWriter(
    "output_video.avi",
    cv2.VideoWriter_fourcc(*'XVID'),
    fps,
    (width, height)
)

print("Processing video...")

frame_count = 0

while True:
    ret, img = cap.read()
    if not ret:
        break

    start_time = time.time()

    img = cv2.resize(img, (width, height))

    # run detection
    detections = model(img, verbose=False)

    for result in detections:
        boxes = result.boxes
        for box in boxes:
            cls_id = int(box.cls[0])
            conf = float(box.conf[0])

            # detect only people
            if cls_id == 0 and conf > 0.4:
                x1, y1, x2, y2 = map(int, box.xyxy[0])

                cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), 2)

                label = f"Player {conf:.2f}"
                cv2.putText(img, label, (x1, y1 - 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                            (0, 255, 0), 2)

    frame_count += 1

    # FPS calculation
    fps_calc = 1 / (time.time() - start_time)
    cv2.putText(img, f"FPS: {int(fps_calc)}", (10, 60),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                (255, 255, 255), 2)

    cv2.putText(img, f"Frame: {frame_count}", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                (255, 255, 255), 2)

    cv2.imshow("Detection", img)
    out.write(img)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        print("Stopped early")
        break

cap.release()
out.release()
cv2.destroyAllWindows()

print(f"Done. Total frames: {frame_count}")
print("Output saved as output_video.avi")