import os
import numpy as np

from utils.face_detection import detect_face
from utils.preprocess import preprocess_face
from utils.feature_extraction import extract_features

from models.svm_model import SVM

X = []
y = []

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

        label += 1

X = np.array(X)
y = np.array(y)

svm = SVM()
svm.fit(X, y)

np.savez(
    "saved_models/svm_model.npz",
    w=svm.w,
    b=svm.b,
    classes=svm.classes_,
)

print("SVM Training Completed")
