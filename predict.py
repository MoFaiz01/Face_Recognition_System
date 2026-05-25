import numpy as np
import sys
from pathlib import Path

from utils.face_detection import detect_face
from utils.preprocess import preprocess_face
from utils.feature_extraction import extract_features

from models.knn_model import KNN

if len(sys.argv) < 2:
    print("Usage: python predict.py <image_path>")
    sys.exit(1)

image_path = Path(sys.argv[1])
if not image_path.exists():
    print(f"File not found: {image_path}")
    sys.exit(1)

model_path = Path("saved_models/knn_model.npy")
labels_path = Path("saved_models/knn_labels.npy")
label_map_path = Path("saved_models/label_map.npy")
if not model_path.exists() or not labels_path.exists() or not label_map_path.exists():
    print("Model files not found. Run: python train_knn.py")
    sys.exit(1)

X_train = np.load(model_path)
y_train = np.load(labels_path)
label_map = np.load(label_map_path, allow_pickle=True).item()

knn = KNN(k=3)
knn.fit(X_train, y_train)

face = detect_face(str(image_path))

if face is not None:

    face = preprocess_face(face)
    features = extract_features(face)

    prediction = knn.predict([features])
    predicted_label = prediction[0]
    predicted_name = label_map.get(predicted_label, f"Unknown ({predicted_label})")

    print("Predicted Label:", predicted_label)
    print("Predicted Name:", predicted_name)

else:
    print("No face detected")
