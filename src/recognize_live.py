import cv2
import numpy as np
import sqlite3
from insightface.app import FaceAnalysis
from scipy.spatial.distance import cosine


# ----------------------
# Load embedding gallery from SQLite
# ----------------------
def load_gallery(db_path="gallery.sqlite"):
    conn = sqlite3.connect(db_path)
    cursor = conn.cursor()
    cursor.execute("SELECT person, embedding FROM embeddings")
    rows = cursor.fetchall()
    gallery = []
    for name, emb_blob in rows:
        emb = np.frombuffer(emb_blob, dtype=np.float32)
        gallery.append((name, emb))
    conn.close()
    return gallery


# ----------------------
# Cosine similarity (1 - distance)
# ----------------------
def find_best_match(query_emb, gallery, threshold=0.35):
    best_score = -1
    best_name = "Unknown"
    for name, db_emb in gallery:
        score = 1 - cosine(query_emb, db_emb)
        if score > best_score:
            best_score = score
            best_name = name
    return (best_name if best_score >= (1 - threshold) else "Unknown", best_score)


# ----------------------
# Initialize camera with working settings
# ----------------------
def init_camera():
    """Initialize camera with the working settings from test_cam.py"""
    camera_index = 0
    print(f"📹 Using camera index {camera_index}")

    # Try DirectShow backend first (works on Windows)
    cap = cv2.VideoCapture(camera_index, cv2.CAP_DSHOW)
    if not cap.isOpened():
        print("❌ DirectShow backend failed, trying default...")
        cap = cv2.VideoCapture(camera_index)
        if not cap.isOpened():
            print("❌ Cannot access webcam.")
            return None

    print("✅ Camera opened successfully!")
    return cap


# ----------------------
# Main Live Loop
# ----------------------
def main():
    print("[INFO] Loading gallery...")
    gallery = load_gallery()

    print("[INFO] Initializing model...")
    model = FaceAnalysis(name="buffalo_l", providers=["CPUExecutionProvider"])
    model.prepare(ctx_id=0)

    print("[INFO] Starting webcam...")
    cap = init_camera()

    if cap is None:
        print("[ERROR] Could not open webcam.")
        return

    print("🎥 Live face recognition started. Press 'q' to quit.")

    while True:
        ret, frame = cap.read()
        if not ret:
            print("[ERROR] Failed to capture frame")
            break

        faces = model.get(frame)

        for face in faces:
            box = face.bbox.astype(int)
            x1, y1, x2, y2 = box
            name, score = find_best_match(face.embedding, gallery)

            # Draw box + label
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(
                frame,
                f"{name} ({score:.2f})",
                (x1, y1 - 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (255, 255, 255),
                2,
            )

        try:
            cv2.imshow("Live Face Recognition", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
        except cv2.error as e:
            print(f"[ERROR] Display error: {e}")
            print("[INFO] GUI display not available. Saving frames instead...")
            # Save the frame instead of displaying
            cv2.imwrite(f"recognition_frame_{len(faces)}_faces.jpg", frame)
            print(f"💾 Saved frame with {len(faces)} detected faces")
            break

    cap.release()
    try:
        cv2.destroyAllWindows()
    except:
        pass
    print("🎉 Face recognition session ended.")


if __name__ == "__main__":
    main()
