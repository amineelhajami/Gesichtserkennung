import os
import urllib.request
import cv2
import numpy as np

CASCADE_URL = "https://raw.githubusercontent.com/opencv/opencv/master/data/haarcascades/haarcascade_frontalface_default.xml"
CASCADE_NAME = "haarcascade_frontalface_default.xml"


def ensure_cascade(path=None):
    if path is None:
        path = os.path.join(os.path.dirname(__file__), CASCADE_NAME)
    if not os.path.exists(path):
        print(f"Haarcascade nicht gefunden, lade herunter nach {path} ...")
        urllib.request.urlretrieve(CASCADE_URL, path)
    return path


def get_face_detector():
    cascade_path = ensure_cascade()
    return cv2.CascadeClassifier(cascade_path)


def local_binary_pattern(gray, P=8, R=1):
    h, w = gray.shape
    lbp = np.zeros((h - 2 * R, w - 2 * R), dtype=np.uint8)
    for i in range(R, h - R):
        for j in range(R, w - R):
            center = gray[i, j]
            code = 0
            for p in range(P):
                theta = 2.0 * np.pi * p / P
                y = i + int(round(-R * np.sin(theta)))
                x = j + int(round(R * np.cos(theta)))
                neighbor = gray[y, x]
                code = (code << 1) | (1 if neighbor >= center else 0)
            lbp[i - R, j - R] = code
    return lbp


def lbp_histogram(gray, P=8, R=1, bins=256):
    lbp = local_binary_pattern(gray, P=P, R=R)
    hist, _ = np.histogram(lbp.ravel(), bins=bins, range=(0, bins))
    hist = hist.astype("float32")
    if hist.sum() > 0:
        hist /= hist.sum()
    return hist
