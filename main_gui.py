import sys
import cv2
import winsound
import numpy as np
from datetime import datetime
from PyQt5.QtWidgets import (
    QApplication,
    QWidget,
    QLabel,
    QPushButton,
    QVBoxLayout,
    QHBoxLayout,
    QLineEdit,
    QTextEdit,
    QMessageBox,
)
from PyQt5.QtGui import QImage, QPixmap
from PyQt5.QtCore import QTimer
from insightface.app import FaceAnalysis
from scipy.spatial.distance import cosine
import sqlite3
import os


# Load gallery
def load_gallery(db_path="src/gallery.sqlite"):
    conn = sqlite3.connect(db_path)
    cursor = conn.cursor()
    cursor.execute("SELECT person, embedding FROM embeddings")
    rows = cursor.fetchall()
    conn.close()
    gallery = [(name, np.frombuffer(emb, dtype=np.float32)) for name, emb in rows]
    return gallery


# Match faces
def find_best_match(query_emb, gallery, threshold=0.35):
    best_score = -1
    best_name = "Unknown"
    for name, db_emb in gallery:
        score = 1 - cosine(query_emb, db_emb)
        if score > best_score:
            best_score = score
            best_name = name
    return (best_name if best_score >= (1 - threshold) else "Unknown", best_score)


# Load watchlist
def load_watchlist(file="wanted.txt"):
    if not os.path.exists(file):
        return set()
    with open(file, "r") as f:
        return set(line.strip() for line in f.readlines())


def save_watchlist(watchlist, file="wanted.txt"):
    with open(file, "w") as f:
        for name in sorted(watchlist):
            f.write(name + "\n")


class FaceApp(QWidget):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Face Recognition Security System")
        self.resize(900, 600)

        self.video_label = QLabel()
        self.log_box = QTextEdit()
        self.log_box.setReadOnly(True)
        self.input_name = QLineEdit()
        self.watchlist = load_watchlist()

        self.start_btn = QPushButton("Start")
        self.start_btn.clicked.connect(self.start_camera)

        self.stop_btn = QPushButton("Stop")
        self.stop_btn.clicked.connect(self.stop_camera)

        self.add_btn = QPushButton("Add to Watchlist")
        self.add_btn.clicked.connect(self.add_to_watchlist)

        self.remove_btn = QPushButton("Remove from Watchlist")
        self.remove_btn.clicked.connect(self.remove_from_watchlist)

        layout = QHBoxLayout()
        left = QVBoxLayout()
        right = QVBoxLayout()

        left.addWidget(self.video_label)
        right.addWidget(QLabel("Watchlist Name:"))
        right.addWidget(self.input_name)
        right.addWidget(self.add_btn)
        right.addWidget(self.remove_btn)
        right.addWidget(self.start_btn)
        right.addWidget(self.stop_btn)
        right.addWidget(QLabel("Detection Log:"))
        right.addWidget(self.log_box)

        layout.addLayout(left, 2)
        layout.addLayout(right, 1)
        self.setLayout(layout)

        self.timer = QTimer()
        self.timer.timeout.connect(self.update_frame)
        self.cap = None

        self.gallery = load_gallery()
        self.model = FaceAnalysis(name="buffalo_l", providers=["CPUExecutionProvider"])
        self.model.prepare(ctx_id=0)

    def start_camera(self):
        self.cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
        if not self.cap.isOpened():
            QMessageBox.warning(self, "Error", "Could not open webcam.")
            return
        self.timer.start(30)
        self.log("Camera started.")

    def stop_camera(self):
        self.timer.stop()
        if self.cap:
            self.cap.release()
            self.cap = None
        self.video_label.clear()
        self.log("Camera stopped.")

    def update_frame(self):
        ret, frame = self.cap.read()
        if not ret:
            return
        faces = self.model.get(frame)

        for face in faces:
            x1, y1, x2, y2 = face.bbox.astype(int)
            name, score = find_best_match(face.embedding, self.gallery)

            is_flagged = name.strip().lower() in {w.lower() for w in self.watchlist}
            label = f"{name} ({score:.2f})"
            color = (0, 0, 255) if is_flagged else (0, 255, 0)

            if is_flagged:
                label = f"⚠️ {label}"
                self.log(f"[ALERT] WANTED: {name} detected!")
                winsound.Beep(1000, 300)  # 1kHz beep for 
                 # Save screenshot
                # In flagged block
                timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                alert_dir = "alerts"
                os.makedirs(alert_dir, exist_ok=True)
                alert_path = os.path.join(alert_dir, f"{name}_{timestamp}.jpg")
                cv2.imwrite(alert_path, frame)
                self.log(f"[SCREENSHOT] Saved: {alert_path}")

            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
            cv2.putText(
                frame, label, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2
            )

        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        h, w, ch = rgb_frame.shape
        bytes_per_line = ch * w
        qt_img = QImage(rgb_frame.data, w, h, bytes_per_line, QImage.Format_RGB888)
        self.video_label.setPixmap(QPixmap.fromImage(qt_img))

    def add_to_watchlist(self):
        name = self.input_name.text().strip()
        if name:
            self.watchlist.add(name)
            save_watchlist(self.watchlist)
            self.log(f"Added to watchlist: {name}")
            self.input_name.clear()

    def remove_from_watchlist(self):
        name = self.input_name.text().strip()
        if name and name in self.watchlist:
            self.watchlist.remove(name)
            save_watchlist(self.watchlist)
            self.log(f"Removed from watchlist: {name}")
            self.input_name.clear()

    def log(self, msg):
        self.log_box.append(msg)


if __name__ == "__main__":
    app = QApplication(sys.argv)
    win = FaceApp()
    win.show()
    sys.exit(app.exec_())
