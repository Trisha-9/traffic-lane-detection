import cv2
import numpy as np
import pandas as pd
from ultralytics import YOLO
from collections import defaultdict
from deep_sort_realtime.deepsort_tracker import DeepSort
import os

# ===============================
# 1. Path to your local video
# ===============================
video_path = os.path.join(os.path.dirname(__file__), "traffic_full (1).mp4")
if not os.path.exists(video_path):
    raise FileNotFoundError(f"Video file not found: {video_path}")

# ===============================
# 2. Config: Save output video?
# ===============================
save_video = True  # Set to False if you don't want output_annotated.mp4

# ===============================
# 3. Load YOLO model & DeepSORT tracker
# ===============================
model = YOLO("yolov8n.pt")
tracker = DeepSort(max_age=30)

# ===============================
# 4. Open video and get properties
# ===============================
cap = cv2.VideoCapture(video_path)
if not cap.isOpened():
    raise RuntimeError("Could not open video")

frame_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
frame_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
fps = cap.get(cv2.CAP_PROP_FPS)
total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

print(f"[INFO] Video length: {total_frames} frames @ {fps:.2f} FPS")

# ===============================
# 5. Define lane polygons
# ===============================
lane_polygons = {
    1: np.array([[100, frame_h], [500, 400], [600, 400], [300, frame_h]]),
    2: np.array([[500, frame_h], [800, 400], [900, 400], [700, frame_h]]),
    3: np.array([[900, frame_h], [1200, 400], [1300, 400], [1100, frame_h]])
}

def get_lane(x, y):
    for lane_num, poly in lane_polygons.items():
        if cv2.pointPolygonTest(poly, (x, y), False) >= 0:
            return lane_num
    return None

# ===============================
# 6. Output video setup (optional)
# ===============================
if save_video:
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter('output_annotated.mp4', fourcc, fps, (frame_w, frame_h))

vehicle_counts = defaultdict(set)
results_data = []
frame_count = 0

# ===============================
# 7. Process frames
# ===============================
while True:
    ret, frame = cap.read()
    if not ret:
        break
    frame_count += 1
    timestamp = frame_count / fps

    detections = model(frame, stream=True, imgsz=640, classes=[2, 3, 5, 7])

    det_list = []
    for det in detections:
        for *xyxy, conf, cls in det.boxes.data.cpu().numpy():
            x1, y1, x2, y2 = map(int, xyxy)
            det_list.append(([x1, y1, x2-x1, y2-y1], float(conf), int(cls)))

    tracks = tracker.update_tracks(det_list, frame=frame)

    for lane_num, poly in lane_polygons.items():
        cv2.polylines(frame, [poly], True, (0, 255, 255), 2)

    for track in tracks:
        if not track.is_confirmed():
            continue
        x1, y1, x2, y2 = track.to_ltrb()
        obj_id = track.track_id
        cx, cy = int((x1+x2)/2), int((y1+y2)/2)

        lane_num = get_lane(cx, cy)
        if lane_num and obj_id not in vehicle_counts[lane_num]:
            vehicle_counts[lane_num].add(obj_id)
            results_data.append({
                "Vehicle_ID": obj_id,
                "Lane": lane_num,
                "Frame": frame_count,
                "Timestamp_sec": round(timestamp, 2)
            })

        color = (0, 255, 0) if lane_num else (0, 0, 255)
        cv2.rectangle(frame, (int(x1), int(y1)), (int(x2), int(y2)), color, 2)
        cv2.putText(frame, f"ID {obj_id} L{lane_num}", (int(x1), int(y1)-5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)

    for lane_num in lane_polygons:
        cv2.putText(frame, f"Lane {lane_num}: {len(vehicle_counts[lane_num])}",
                    (50, 50 + lane_num*30), cv2.FONT_HERSHEY_SIMPLEX,
                    0.8, (255, 255, 255), 2)

    if save_video:
        out.write(frame)

cap.release()
if save_video:
    out.release()
cv2.destroyAllWindows()

# ===============================
# 8. Save results
# ===============================
df = pd.DataFrame(results_data)
df.to_csv("vehicle_counts.csv", index=False)
np.save("vehicle_counts.npy", df.to_records(index=False))

print("\n===== Final Vehicle Counts =====")
for lane_num in sorted(vehicle_counts.keys()):
    print(f"Lane {lane_num}: {len(vehicle_counts[lane_num])}")

print("\nFiles saved:")
if save_video:
    print(" - output_annotated.mp4")
print(" - vehicle_counts.csv")
print(" - vehicle_counts.npy")
