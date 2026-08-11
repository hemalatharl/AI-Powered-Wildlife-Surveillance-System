import cv2
import numpy as np
import tensorflow as tf
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input, decode_predictions

# Load MobileNetV2 model for general object detection
model = tf.keras.applications.MobileNetV2(weights='imagenet')

# Load pre-trained Haar Cascade for helmet detection (replace path if necessary)
helmet_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')  # Replace with actual helmet cascade if available

# Start webcam
cap = cv2.VideoCapture(0)

print("Press 'q' to quit.")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # Resize and preprocess frame for MobileNetV2
    img = cv2.resize(frame, (224, 224))
    x = np.expand_dims(img, axis=0)
    x = preprocess_input(x)

    # Make prediction with MobileNetV2
    preds = model.predict(x)
    label = decode_predictions(preds, top=1)[0][0]
    class_name = label[1]  # e.g., 'Egyptian_cat'
    confidence = label[2]

    # Initialize text to display
    text = f"Object: {class_name}, Confidence: {confidence:.2f}"

    # Detect helmets using Haar Cascade
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    helmets = helmet_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(30, 30))

    # Check if helmet is detected
    if len(helmets) > 0:
        cv2.putText(frame, "Helmet Detected", (10, 70), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 2)
    else:
        cv2.putText(frame, "No Helmet", (10, 70), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)

    # Display predictions from MobileNetV2 on frame
    cv2.putText(frame, text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 1)

    # Display the frame
    cv2.imshow("Live Detection", frame)

    # Press 'q' to quit
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# Cleanup
cap.release()
cv2.destroyAllWindows()