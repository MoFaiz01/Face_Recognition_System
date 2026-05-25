import os
import numpy as np

from utils.face_detection import detect_face
from utils.preprocess import preprocess_face
from utils.feature_extraction import extract_features
from models.knn_model import KNN
from models.svm_model import SVM


def load_dataset(dataset_path="dataset"):
    X = []
    y = []
    label_map = {}
    label = 0

    for person_name in os.listdir(dataset_path):
        person_folder = os.path.join(dataset_path, person_name)
        if not os.path.isdir(person_folder):
            continue

        for image_name in os.listdir(person_folder):
            image_path = os.path.join(person_folder, image_name)
            face = detect_face(image_path)
            if face is None:
                continue

            face = preprocess_face(face)
            features = extract_features(face)
            X.append(features)
            y.append(label)

        label_map[label] = person_name
        label += 1

    return np.array(X), np.array(y), label_map


def stratified_split(X, y, test_ratio=0.2, seed=42):
    rng = np.random.default_rng(seed)
    train_indices = []
    test_indices = []

    for cls in np.unique(y):
        cls_indices = np.where(y == cls)[0]
        rng.shuffle(cls_indices)
        split_idx = max(1, int(len(cls_indices) * (1 - test_ratio)))
        split_idx = min(split_idx, len(cls_indices) - 1) if len(cls_indices) > 1 else 1

        train_indices.extend(cls_indices[:split_idx])
        test_indices.extend(cls_indices[split_idx:])

    train_indices = np.array(train_indices, dtype=int)
    test_indices = np.array(test_indices, dtype=int)

    return X[train_indices], X[test_indices], y[train_indices], y[test_indices]


def accuracy(y_true, y_pred):
    return float(np.mean(y_true == y_pred))


def confusion_matrix(y_true, y_pred, classes):
    class_to_idx = {c: i for i, c in enumerate(classes)}
    cm = np.zeros((len(classes), len(classes)), dtype=int)

    for true_label, pred_label in zip(y_true, y_pred):
        cm[class_to_idx[true_label], class_to_idx[pred_label]] += 1

    return cm


def print_confusion_matrix(cm, classes, label_map):
    names = [label_map[int(c)] for c in classes]
    print("\nConfusion Matrix (rows=true, cols=pred):")
    print("Classes:", names)
    print(cm)


def main():
    X, y, label_map = load_dataset("dataset")

    if len(X) == 0:
        print("No valid faces found in dataset.")
        return

    if len(np.unique(y)) < 2:
        print("Need at least 2 classes to evaluate models.")
        return

    X_train, X_test, y_train, y_test = stratified_split(X, y, test_ratio=0.2, seed=42)

    knn = KNN(k=3)
    knn.fit(X_train, y_train)
    knn_preds = np.array(knn.predict(X_test))
    knn_acc = accuracy(y_test, knn_preds)

    svm = SVM()
    svm.fit(X_train, y_train)
    svm_preds = np.array(svm.predict(X_test))
    svm_acc = accuracy(y_test, svm_preds)

    classes = np.unique(y_test)
    print(f"Samples: total={len(X)}, train={len(X_train)}, test={len(X_test)}")
    print(f"KNN Accuracy: {knn_acc:.4f}")
    print_confusion_matrix(confusion_matrix(y_test, knn_preds, classes), classes, label_map)

    print(f"\nSVM Accuracy: {svm_acc:.4f}")
    print_confusion_matrix(confusion_matrix(y_test, svm_preds, classes), classes, label_map)


if __name__ == "__main__":
    main()
