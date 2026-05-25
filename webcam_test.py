import cv2
import numpy as np
from pathlib import Path

from models.knn_model import KNN
from utils.preprocess import preprocess_face
from utils.feature_extraction import extract_features

# Model paths
model_path = Path("saved_models/knn_model.npy")
labels_path = Path("saved_models/knn_labels.npy")
label_map_path = Path("saved_models/label_map.npy")

# Verify model files exist
if not model_path.exists() or not labels_path.exists() or not label_map_path.exists():
    raise FileNotFoundError("KNN model files not found. Run: python train_knn.py")

# Load trained model and labels
X_train = np.load(model_path)
y_train = np.load(labels_path)
label_map = np.load(label_map_path, allow_pickle=True).item()

# Initialize KNN classifier
knn = KNN(k=3)
knn.fit(X_train, y_train)

# Load face cascade classifier
face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)

# Start webcam capture
camera = cv2.VideoCapture(0)
if not camera.isOpened():
    raise RuntimeError("Cannot open webcam. Ensure camera is connected and accessible.")

# Real-time face recognition loop
print("Webcam stream running. Press 'q' to quit.")
frame_count = 0

while True:
    ret, frame = camera.read()
    if not ret:
        print("Error: Failed to read frame from camera.")
        break

    frame_count += 1
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, 1.3, 5, minSize=(30, 30))

    # Add frame counter and status text
    cv2.putText(frame, f"Faces detected: {len(faces)}", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (200, 200, 200), 2)
    cv2.putText(frame, "Press 'q' to exit", (10, frame.shape[0] - 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)

    # Process each detected face
    for (x, y, w, h) in faces:
        face = gray[y:y + h, x:x + w]
        face = preprocess_face(face)
        features = extract_features(face)
        predicted_label = knn.predict([features])[0]
        predicted_name = label_map.get(predicted_label, f"Unknown ({predicted_label})")

        # Draw bounding box with person name
        cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 3)
        cv2.putText(
            frame,
            str(predicted_name),
            (x, y - 15),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 255, 0),
            2,
        )
        # Draw confidence info
        cv2.putText(
            frame,
            f"ID: {predicted_label}",
            (x, y + h + 25),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (100, 200, 255),
            1,
        )

    cv2.imshow("Real-Time Face Recognition (Press 'q' to exit)", frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        print(f"Exiting. Processed {frame_count} frames.")
        break

camera.release()
cv2.destroyAllWindows()
