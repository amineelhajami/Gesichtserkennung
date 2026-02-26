import os
import cv2
import argparse
from lbp import get_face_detector


def main(label, count, out_dir):
    cap = cv2.VideoCapture(0)
    detector = get_face_detector()
    label_dir = os.path.join(out_dir, label)
    os.makedirs(label_dir, exist_ok=True)
    saved = 0
    print("Drücke 'c' zum Capturen, 'q' zum Beenden")
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = detector.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5)
        for (x, y, w, h) in faces:
            cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
        cv2.imshow('Capture', frame)
        key = cv2.waitKey(1) & 0xFF
        if key == ord('c'):
            if len(faces) > 0:
                x, y, w, h = faces[0]
                face = gray[y:y + h, x:x + w]
                face = cv2.resize(face, (100, 100))
                path = os.path.join(label_dir, f"{saved:04d}.png")
                cv2.imwrite(path, face)
                saved += 1
                print(f"Gespeichert: {path} ({saved}/{count})")
                if saved >= count:
                    print("Ausreichend Bilder gesammelt.")
                    cap.release()
                    cv2.destroyAllWindows()
                    return
            else:
                print("Kein Gesicht erkannt zum Speichern.")
        elif key == ord('q'):
            break
    cap.release()
    cv2.destroyAllWindows()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Gesichter sammeln für Dataset')
    parser.add_argument('--label', required=True, help='Label/Name der Person')
    parser.add_argument('--count', type=int, default=50, help='Anzahl Bilder')
    parser.add_argument('--out', default='dataset', help='Ausgabeordner')
    args = parser.parse_args()
    main(args.label, args.count, args.out)
