import cv2
import numpy as np
from lbp import get_face_detector, lbp_histogram


def recognize(threshold=0.6):
    data = np.load('model.npz', allow_pickle=True)
    features = data['features']
    labels = data['labels']
    detector = get_face_detector()
    cap = cv2.VideoCapture(0)
    print("Drücke 'q' zum Beenden")
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = detector.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5)
        for (x, y, w, h) in faces:
            face = gray[y:y + h, x:x + w]
            face = cv2.resize(face, (100, 100))
            hist = lbp_histogram(face, P=8, R=1, bins=256)
            dists = np.linalg.norm(features - hist, axis=1)
            idx = np.argmin(dists)
            best = labels[idx]
            dist = dists[idx]
            text = f"{best} ({dist:.3f})" if dist < threshold else "Unknown"
            cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
            cv2.putText(frame, text, (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
        cv2.imshow('Recognition', frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
    cap.release()
    cv2.destroyAllWindows()


if __name__ == '__main__':
    recognize()
