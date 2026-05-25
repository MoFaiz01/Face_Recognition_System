import os
import numpy as np

from utils.face_detection import detect_face
from utils.preprocess import preprocess_face
from utils.feature_extraction import extract_features

from models.knn_model import KNN

X = []
y = []
label_map = {}

dataset_path = "dataset"

label = 0

for person_name in os.listdir(dataset_path):

    person_folder = os.path.join(dataset_path, person_name)

    if os.path.isdir(person_folder):

        for image_name in os.listdir(person_folder):

            image_path = os.path.join(person_folder, image_name)

            face = detect_face(image_path)

            if face is not None:
                face = preprocess_face(face)
                features = extract_features(face)

                X.append(features)
                y.append(label)

        label_map[label] = person_name
        label += 1

X = np.array(X)
y = np.array(y)

knn = KNN(k=3)
knn.fit(X, y)

np.save("saved_models/knn_model.npy", X)
np.save("saved_models/knn_labels.npy", y)
np.save("saved_models/label_map.npy", label_map)

print("KNN Training Completed")
