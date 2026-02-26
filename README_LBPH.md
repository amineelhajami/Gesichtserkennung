# LBPH Gesichtserkennung (einfach)

Dieses kleines Projekt demonstriert eine einfache Gesichtserkennung basierend auf Local Binary Patterns Histogram (LBPH).

Vorgehen:
- `capture_faces.py`: Gesichter per Webcam sammeln und im `dataset/<label>/` ablegen.
- `extract_features.py`: Gesichter laden, LBP berechnen und Histogramme als `features.npy`/`labels.npy` speichern.
- `train_knn.py`: Speichert ein einfaches nearest-neighbor Model in `model.npz`.
- `recognize.py`: Echtzeit-Erkennung per Webcam mit dem gespeicherten Modell.

Installation:

1. Python-Umgebung erstellen (empfohlen):

```bash
python -m venv venv
venv\Scripts\activate   # Windows
pip install -r requirements.txt
```

2. Gesichter sammeln (beispiel):

```bash
python capture_faces.py --label Alice --count 50 --out dataset
python capture_faces.py --label Bob --count 50 --out dataset
```

Drücke während der Aufnahme `c` um ein Bild zu speichern, `q` zum Abbruch.

3. Features extrahieren und Modell speichern:

```bash
python extract_features.py
python train_knn.py
```

4. Echtzeit-Erkennung starten:

```bash
python recognize.py
```

Hinweise:
- Haarcascade wird automatisch heruntergeladen, falls noch nicht vorhanden.
- Dieses Projekt verwendet ein einfaches k-NN Verfahren über L2-Distanz auf normalisierten LBP-Histogrammen; es ist für Lehrzwecke gedacht.
- Schwellenwert (`threshold`) in `recognize.py` kann angepasst werden.
