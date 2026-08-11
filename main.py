import cv2
import torch
import supervision as sv
from ultralytics import YOLO
from matplotlib import pyplot as plt
import temp
model = YOLO('yolov5su.pt')
model.classes=[0] 
model.conf = 0.6 
video_path = "Screen Recording 2025-02-20 134147.mp4"
cap = cv2.VideoCapture(video_path)
fourcc = cv2.VideoWriter_fourcc(*'mp4v') 
output_path = "result.mp4"
out = cv2.VideoWriter(output_path, fourcc, int(cap.get(5)), 
                      (int(cap.get(3)), int(cap.get(4))))
def process_frame(frame):
    result = model(frame, conf=0.6, classes=[0])[0]
    detections = sv.Detections.from_ultralytics(result)
    box_annotator = sv.BoxAnnotator()
    annotated_frame = box_annotator.annotate(scene=frame.copy(), detections=detections)
    return annotated_frame
while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break
    annotated_frame = process_frame(frame)
    out.write(annotated_frame)
    cv2.imshow("Suspicious Activity Detection", annotated_frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break
cap.release()
out.release()
cv2.destroyAllWindows()
