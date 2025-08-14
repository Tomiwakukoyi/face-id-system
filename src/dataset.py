import os
import cv2
import random
import numpy as np
from torchvision.datasets import LFWPeople
from retinaface import RetinaFace
from insightface.app import FaceAnalysis
from tqdm import tqdm
from PIL import Image

# ----------------------
# Config paths
# ----------------------
RAW_DIR = "data/raw"
PROCESSED_DIR = "data/processed"
CELEBA_DIR = os.path.join(RAW_DIR, "celeba/img_align_celeba")
VOLUNTEER_DIR = os.path.join(RAW_DIR, "volunteers")

# Make sure processed folder exists
os.makedirs(PROCESSED_DIR, exist_ok=True)


# ----------------------
# Face detector setup
# ----------------------
def initialize_detector():
    print("[INFO] Initializing face detector...")
    try:
        detector = FaceAnalysis(name="buffalo_l", providers=["CPUExecutionProvider"])
        detector.prepare(ctx_id=0, det_size=(640, 640))
        print("[SUCCESS] Face detector initialized successfully")
        return detector
    except Exception as e:
        print(f"[ERROR] Failed to initialize face detector: {e}")
        print("[INFO] This might be because the model needs to be downloaded.")
        print("[INFO] Try running: pip install insightface[onnxruntime]")
        return None


detector = initialize_detector()
if detector is None:
    print("[ERROR] Cannot proceed without face detector")
    exit(1)


def test_detector():
    """Test the detector on a sample image"""
    print("[INFO] Testing face detector...")
    celeb_dir = os.path.join(RAW_DIR, "celeba/img_align_celeba")
    if os.path.exists(celeb_dir):
        img_files = [
            f for f in os.listdir(celeb_dir) if f.endswith((".jpg", ".png", ".jpeg"))
        ]
        if img_files:
            test_img_path = os.path.join(celeb_dir, img_files[0])
            print(f"[INFO] Testing on: {test_img_path}")

            img = cv2.imread(test_img_path)
            if img is not None:
                faces = detector.get(img)
                print(f"[INFO] Detected {len(faces)} faces")
                if faces:
                    print(
                        f"[SUCCESS] Test passed - face detected with confidence: {faces[0].det_score}"
                    )
                    return True
                else:
                    print("[WARNING] No faces detected in test image")
                    return False
            else:
                print(f"[ERROR] Could not load test image")
                return False
        else:
            print("[ERROR] No test images found")
            return False
    else:
        print(f"[ERROR] Test directory not found: {celeb_dir}")
        return False


def align_and_save(img: np.ndarray, save_path: str, verbose=True):
    if img is None:
        if verbose:
            print(f"[WARNING] Could not read image for {save_path}")
        return False

    try:
        faces = detector.get(img)
        if not faces:
            if verbose:
                print(f"[INFO] No face detected in {save_path}")
            return False

        # Try to get aligned face with different methods
        face = faces[0]
        aligned = face.aligned_face  # (112x112, RGB)

        if aligned is None:
            # Try alternative alignment method
            try:
                # Use the original image with detected face
                bbox = face.bbox.astype(int)
                x1, y1, x2, y2 = bbox
                face_img = img[y1:y2, x1:x2]
                if face_img.size > 0:
                    # Resize to larger size for better detection (224x224 instead of 112x112)
                    face_img = cv2.resize(face_img, (224, 224))
                    cv2.imwrite(save_path, face_img)  # Already in BGR format
                    if verbose:
                        print(f"[INFO] Used fallback alignment for {save_path}")
                    return True
            except Exception as e:
                if verbose:
                    print(f"[DEBUG] Fallback alignment also failed: {e}")

            if verbose:
                print(f"[WARNING] Alignment failed for {save_path}")
            return False

        # Resize the aligned face to larger size for better detection
        aligned_large = cv2.resize(aligned, (224, 224))
        aligned_bgr = cv2.cvtColor(aligned_large, cv2.COLOR_RGB2BGR)
        cv2.imwrite(save_path, aligned_bgr)
        return True
    except Exception as e:
        if verbose:
            print(
                f"[ERROR] Exception during face detection/alignment for {save_path}: {e}"
            )
        return False


# ----------------------
# LFW Dataset Handler
# ----------------------
import shutil


def process_lfw():
    print("[INFO] Copying already-aligned LFW (deepfunneled)...")
    lfw_path = os.path.join(RAW_DIR, "lfw-deepfunneled")
    for person in os.listdir(lfw_path):
        person_dir = os.path.join(lfw_path, person)
        if not os.path.isdir(person_dir):
            continue
        out_dir = os.path.join(PROCESSED_DIR, person)
        os.makedirs(out_dir, exist_ok=True)
        for img_file in os.listdir(person_dir):
            src = os.path.join(person_dir, img_file)
            dst = os.path.join(out_dir, img_file)
            shutil.copy(src, dst)


# ----------------------
# CelebA Dataset Handler
# ----------------------


def process_celeba(max_valid=500, max_tries=3000):
    print(
        f"[INFO] Filtering CelebA for {max_valid} usable faces (max {max_tries} tries)..."
    )
    celeb_dir = os.path.join(RAW_DIR, "celeba/img_align_celeba")
    img_files = sorted(os.listdir(celeb_dir))
    selected = 0
    tried = 0

    os.makedirs(os.path.join(PROCESSED_DIR, "CelebA"), exist_ok=True)

    with tqdm(total=max_valid, desc="Processing CelebA") as pbar:
        while selected < max_valid and tried < max_tries:
            img_name = img_files[tried]
            img_path = os.path.join(celeb_dir, img_name)
            img = cv2.imread(img_path)

            save_path = os.path.join(PROCESSED_DIR, "CelebA", f"celeb_{selected}.jpg")
            success = align_and_save(
                img, save_path, verbose=False
            )  # Less verbose for batch processing

            tried += 1
            if success:
                selected += 1
                pbar.update(1)

            # Update progress bar description
            pbar.set_description(f"CelebA: {selected}/{max_valid} (tried: {tried})")

    print(
        f"[DONE] CelebA filtered: {selected} usable faces saved out of {tried} tried."
    )


# ----------------------
# Volunteer Dataset Handler
# ----------------------
def process_volunteers():
    print("[INFO] Processing volunteer images...")
    for person in os.listdir(VOLUNTEER_DIR):
        person_dir = os.path.join(VOLUNTEER_DIR, person)
        if not os.path.isdir(person_dir):
            continue
        out_dir = os.path.join(PROCESSED_DIR, person)
        os.makedirs(out_dir, exist_ok=True)
        for img_file in os.listdir(person_dir):
            img_path = os.path.join(person_dir, img_file)
            img = cv2.imread(img_path)
            save_path = os.path.join(out_dir, img_file)
            align_and_save(img, save_path)


# ----------------------
# Entry point
# ----------------------
if __name__ == "__main__":
    # Test the detector first
    if not test_detector():
        print("[ERROR] Face detector test failed. Please check the setup.")
        exit(1)

    process_lfw()
    process_celeba()
    process_volunteers()
    print("[DONE] All datasets aligned and saved to:", PROCESSED_DIR)
