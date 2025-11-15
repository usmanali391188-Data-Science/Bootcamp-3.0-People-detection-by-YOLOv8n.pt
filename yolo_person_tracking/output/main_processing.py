import cv2
import numpy as np
from ultralytics import YOLO

# --- IOU function
def iou(box1, box2):
    x1, y1, x2, y2 = box1
    a1, b1, a2, b2 = box2

    ix1 = max(x1, a1)
    iy1 = max(y1, b1)
    ix2 = min(x2, a2)
    iy2 = min(y2, b2)

    inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
    area1 = (x2 - x1) * (y2 - y1)
    area2 = (a2 - a1) * (b2 - b1)

    union = area1 + area2 - inter
    return inter / union if union > 0 else 0


# --- Simple IoU Tracker
class Tracker:
    def __init__(self, threshold=0.4):
        self.threshold = threshold
        self.tracks = {}
        self.next_id = 0

    def update(self, detections):
        new_tracks = {}
        used = []

        for tid, tb in self.tracks.items():
            best_iou = 0
            best_db = None

            for det in detections:
                score = iou(tb, det)
                if score > best_iou:
                    best_iou = score
                    best_db = det

            if best_iou > self.threshold:
                new_tracks[tid] = best_db
                used.append(best_db)

        for det in detections:
            if det not in used:
                new_tracks[self.next_id] = det
                self.next_id += 1

        self.tracks = new_tracks
        return new_tracks


# --- MAIN VIDEO PROCESS FUNCTION
def process_video(input_path, output_path):

    model = YOLO("yolov8n.pt")
    tracker = Tracker()

    cap = cv2.VideoCapture(input_path)
    w = int(cap.get(3))
    h = int(cap.get(4))
    fps = int(cap.get(5))

    # video writer
    writer = cv2.VideoWriter(output_path,
                             cv2.VideoWriter_fourcc(*"mp4v"),
                             fps, (w, h))

    unique_ids = set()

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        results = model(frame, classes=[0], verbose=False)

        detections = []
        for r in results:
            for box in r.boxes:
                x1, y1, x2, y2 = box.xyxy[0].cpu().numpy().astype(int)
                detections.append([x1, y1, x2, y2])

        tracked = tracker.update(detections)

        # Draw boxes
        for tid, box in tracked.items():
            x1, y1, x2, y2 = box
            unique_ids.add(tid)

            cv2.rectangle(frame, (x1, y1), (x2, y2), (0,255,0), 2)
            cv2.putText(frame, f"ID {tid}", (x1, y1 - 5),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,255,0), 2)

        writer.write(frame)

    cap.release()
    writer.release()

    return len(unique_ids)
