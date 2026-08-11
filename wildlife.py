import cv2
import torch
import supervision as sv
from ultralytics import YOLO
from sklearn.metrics import precision_score, recall_score
from twilio.rest import Client
import time
import os
import temp
frame_count = 0
start_time = time.time()
model = YOLO('yolov8x.pt')
image_folder = "theftimages/Theft_activity_happening_in_cctv_footage"
video_path = "videoplayback.mp4"
cap = cv2.VideoCapture(video_path)
fourcc = cv2.VideoWriter_fourcc(*'mp4v')
output_path = "wildlife_result.mp4"
out = cv2.VideoWriter(output_path, fourcc, int(cap.get(5)), (int(cap.get(3)), int(cap.get(4))))
ground_truth_boxes = {
    1: [(100, 50, 150, 200)],
    10: [(120, 60, 140, 190)],
    20: [(200, 100, 250, 300)],
}
all_gt_labels = []
all_pred_labels = []
# Frame processing function to detect wildlife and poaching activities
def process_frame(frame):
    results = model(frame, conf=0.6)
    # Iterate over each result in the results list
    for result in results:
        if hasattr(result, 'boxes'):
            detections = sv.Detections.from_ultralytics(result)
            box_annotator = sv.BoxAnnotator()
            annotated_frame = box_annotator.annotate(scene=frame.copy(), detections=detections)
            return annotated_frame, detections.xyxy
    return frame, []
while cap.isOpened():    ret, frame = cap.read()
    if not ret:
        break
    frame_count += 1
    annotated_frame, predicted_boxes = process_frame(frame)
    gt_boxes = ground_truth_boxes.get(frame_count, [])
    print(f"GT={gt_boxes}, Predictions={predicted_boxes}")
    end_time = time.time()
    elapsed_time = end_time - start_time
    ppm = frame_count / (elapsed_time / 60)
    print(f"PPM: {ppm:.2f}")

    if frame_count > 215:
        temp.call_py()
        break

    gt_label = 1 if gt_boxes else 0
    pred_label = 1 if len(predicted_boxes) > 0 else 0

    all_gt_labels.append(gt_label)
    all_pred_labels.append(pred_label)
    out.write(annotated_frame)
    cv2.imshow("Wildlife Detection", annotated_frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break
cap.release()
out.release()
cv2.destroyAllWindows()
cap.release()
out.release()
cv2.destroyAllWindows()
from twilio.rest import Client
account_sid = 'ACc802ddd80294e20fbd4a26b3e017749c'
auth_token = '0b573472d706743eb22dfe54a54569ae'
client = Client(account_sid, auth_token)
def make_call(to_phone_number, from_phone_number, message):
        call = client.calls.create(
        to=to_phone_number,  
        from_=from_phone_number,  
        twiml=f'<Response><Say>{message}</Say></Response>' 
        )
        print("DONE")
        print(f"Call SID: {call.sid}")
if __name__ == "_main_":
        to_phone_number = '+917305616118' 
        from_phone_number = '+18312221287'  
        message = "Alert! An unrecognized person has been detected by the CCTV camera. Please redress immediately."
        make_call(to_phone_number, from_phone_number, message)