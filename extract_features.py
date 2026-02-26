import os
import cv2
import numpy as np
from lbp import get_face_detector, lbp_histogram


def process_dataset(dataset_dir='dataset'):
    detector = get_face_detector()
    features = []
    labels = []
    for label in os.listdir(dataset_dir):
        label_path = os.path.join(dataset_dir, label)
        if not os.path.isdir(label_path):
            continue
        for fname in os.listdir(label_path):
            if not fname.lower().endswith(('.png', '.jpg', '.jpeg')):
                continue
            path = os.path.join(label_path, fname)
            img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
            if img is None:
                continue
            faces = detector.detectMultiScale(img, scaleFactor=1.1, minNeighbors=5)
            if len(faces) == 0:
                # assume image already cropped
                face = cv2.resize(img, (100, 100))
            else:
                x, y, w, h = faces[0]
                face = img[y:y + h, x:x + w]
                face = cv2.resize(face, (100, 100))
            hist = lbp_histogram(face, P=8, R=1, bins=256)
            features.append(hist)
            labels.append(label)
    features = np.vstack(features)
    labels = np.array(labels)
    np.save('features.npy', features)
    np.save('labels.npy', labels)
    print(f"Extrahierte {len(labels)} Features")


if __name__ == '__main__':
    process_dataset()
