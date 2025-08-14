import os
import sqlite3
import cv2
import numpy as np
from insightface.app import FaceAnalysis
from tqdm import tqdm

# ----------------------
# Config
# ----------------------
PROCESSED_DIR = "data/processed"
DB_PATH = "gallery.sqlite"

# ----------------------
# Initialize InsightFace model with more lenient settings
# ----------------------
print("[INFO] Initializing embedding model...")
model = FaceAnalysis(
    name="buffalo_l",
    providers=["CPUExecutionProvider"],
    allowed_modules=["detection", "recognition"],
)
model.prepare(ctx_id=0, det_size=(640, 640))
print("[SUCCESS] Embedding model loaded.")


# ----------------------
# SQLite Setup
# ----------------------
def init_db(path):
    conn = sqlite3.connect(path)
    c = conn.cursor()
    c.execute(
        """
        CREATE TABLE IF NOT EXISTS embeddings (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            person TEXT NOT NULL,
            image TEXT NOT NULL,
            embedding BLOB NOT NULL
        )
    """
    )
    conn.commit()
    return conn


conn = init_db(DB_PATH)
cursor = conn.cursor()


# ----------------------
# Enhanced face detection with debugging
# ----------------------
def detect_faces_with_debug(img, img_path):
    """Enhanced face detection with debugging information"""
    if img is None:
        print(f"[ERROR] Image is None: {img_path}")
        return []

    # Print image information
    print(f"[DEBUG] Image shape: {img.shape}, dtype: {img.dtype}")
    print(f"[DEBUG] Image min/max values: {img.min()}/{img.max()}")

    # Check if image is too small
    if img.shape[0] < 80 or img.shape[1] < 80:
        print(f"[WARNING] Image too small: {img.shape}")
        return []

    # Ensure image is in the right format
    if len(img.shape) == 3 and img.shape[2] == 3:
        # Convert BGR to RGB if needed
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    else:
        print(f"[WARNING] Unexpected image format: {img.shape}")
        return []

    try:
        # Try detection with different approaches
        faces = model.get(img_rgb)
        print(f"[DEBUG] Detected {len(faces)} faces")

        if not faces:
            # Try with the original BGR image
            print("[DEBUG] Trying with BGR image...")
            faces = model.get(img)
            print(f"[DEBUG] BGR detection: {len(faces)} faces")

        if not faces and (img.shape[0] < 200 or img.shape[1] < 200):
            # Try resizing small images to larger size
            print("[DEBUG] Trying with resized image...")
            resized = cv2.resize(img, (256, 256))
            faces = model.get(resized)
            print(f"[DEBUG] Resized detection: {len(faces)} faces")

        return faces

    except Exception as e:
        print(f"[ERROR] Detection failed: {e}")
        return []


# ----------------------
# Process aligned images with enhanced debugging
# ----------------------
print("[INFO] Generating embeddings from processed images...")

people = os.listdir(PROCESSED_DIR)
total_processed = 0
total_skipped = 0

for person in tqdm(people, desc="Processing identities"):
    person_dir = os.path.join(PROCESSED_DIR, person)
    if not os.path.isdir(person_dir):
        continue

    print(f"\n[INFO] Processing person: {person}")
    person_processed = 0
    person_skipped = 0

    for img_file in os.listdir(person_dir):
        img_path = os.path.join(person_dir, img_file)

        # Read image
        img = cv2.imread(img_path)
        if img is None:
            print(f"[SKIP] Cannot read: {img_path}")
            total_skipped += 1
            person_skipped += 1
            continue

        # Enhanced face detection
        faces = detect_faces_with_debug(img, img_path)

        if not faces:
            print(f"[SKIP] No face found in {img_path}")
            total_skipped += 1
            person_skipped += 1
            continue

        # Use the first detected face
        face = faces[0]
        print(f"[SUCCESS] Face detected with confidence: {face.det_score:.3f}")

        emb = face.embedding.astype(np.float32).tobytes()

        cursor.execute(
            """
            INSERT INTO embeddings (person, image, embedding) 
            VALUES (?, ?, ?)
        """,
            (person, img_file, emb),
        )

        total_processed += 1
        person_processed += 1

    print(f"[SUMMARY] {person}: {person_processed} processed, {person_skipped} skipped")

conn.commit()
conn.close()

print(
    f"\n[FINAL SUMMARY] Total processed: {total_processed}, Total skipped: {total_skipped}"
)
print(f"[DONE] Embeddings stored in: {DB_PATH}")
