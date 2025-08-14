import os
import time
import cv2
import numpy as np
import sqlite3
import random
from collections import defaultdict
from sklearn.metrics import roc_curve, auc, accuracy_score
from sklearn.model_selection import train_test_split
from scipy.spatial.distance import cosine
from insightface.app import FaceAnalysis
import matplotlib.pyplot as plt
from tqdm import tqdm
import warnings

warnings.filterwarnings("ignore")


class FaceRecognitionEvaluator:
    def __init__(
        self,
        db_path="gallery.sqlite",
        processed_dir="data/processed",
    ):
        self.db_path = db_path
        self.processed_dir = processed_dir
        self.model = None
        self.gallery = None
        self.threshold = 0.35

        # Initialize model
        print("[INFO] Initializing InsightFace model...")
        self.model = FaceAnalysis(name="buffalo_l", providers=["CPUExecutionProvider"])
        self.model.prepare(ctx_id=0, det_size=(640, 640))

        # Load gallery
        self.load_gallery()

    def load_gallery(self):
        """Load face embeddings from database"""
        print("[INFO] Loading gallery embeddings...")
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        cursor.execute("SELECT person, embedding FROM embeddings")
        rows = cursor.fetchall()
        conn.close()

        self.gallery = [
            (name, np.frombuffer(emb, dtype=np.float32)) for name, emb in rows
        ]
        print(f"[INFO] Loaded {len(self.gallery)} gallery embeddings")

    def find_best_match(self, query_emb, threshold=None):
        """Find best match in gallery"""
        if threshold is None:
            threshold = self.threshold

        best_score = -1
        best_name = "Unknown"

        for name, db_emb in self.gallery:
            score = 1 - cosine(query_emb, db_emb)
            if score > best_score:
                best_score = score
                best_name = name

        return (best_name if best_score >= (1 - threshold) else "Unknown", best_score)

    def extract_face_embedding(self, image_path):
        """Extract face embedding from image"""
        try:
            img = cv2.imread(image_path)
            if img is None:
                return None

            faces = self.model.get(img)
            if not faces:
                return None

            return faces[0].embedding
        except Exception as e:
            print(f"[ERROR] Failed to extract embedding from {image_path}: {e}")
            return None

    def generate_verification_pairs(self, num_pairs=100):
        """Generate genuine and impostor pairs for verification"""
        print("[INFO] Generating verification pairs...")

        # Get all available identities
        identities = {}
        for name, _ in self.gallery:
            person_dir = os.path.join(self.processed_dir, name)
            if os.path.exists(person_dir):
                image_files = [
                    f
                    for f in os.listdir(person_dir)
                    if f.endswith((".jpg", ".png", ".jpeg"))
                ]
                if len(image_files) >= 2:
                    identities[name] = [
                        os.path.join(person_dir, f) for f in image_files
                    ]

        genuine_pairs = []
        impostor_pairs = []

        # Generate genuine pairs (same person, different images)
        for name, images in identities.items():
            if len(images) >= 2:
                for i in range(min(len(images), 5)):  # Limit pairs per person
                    for j in range(i + 1, min(len(images), i + 3)):
                        genuine_pairs.append((images[i], images[j], 1))

        # Generate impostor pairs (different people)
        identity_list = list(identities.keys())
        for _ in range(len(genuine_pairs)):
            if len(identity_list) >= 2:
                person1, person2 = random.sample(identity_list, 2)
                img1 = random.choice(identities[person1])
                img2 = random.choice(identities[person2])
                impostor_pairs.append((img1, img2, 0))

        # Combine and shuffle
        all_pairs = genuine_pairs + impostor_pairs
        random.shuffle(all_pairs)

        print(
            f"[INFO] Generated {len(genuine_pairs)} genuine pairs and {len(impostor_pairs)} impostor pairs"
        )
        return all_pairs

    def compute_verification_metrics(self, pairs):
        """Compute verification accuracy, FAR, FRR, and ROC AUC"""
        print("[INFO] Computing verification metrics...")

        scores = []
        labels = []
        predictions = []

        for img1_path, img2_path, true_label in tqdm(pairs, desc="Processing pairs"):
            # Extract embeddings
            emb1 = self.extract_face_embedding(img1_path)
            emb2 = self.extract_face_embedding(img2_path)

            if emb1 is None or emb2 is None:
                continue

            # Compute similarity score
            score = 1 - cosine(emb1, emb2)
            scores.append(score)
            labels.append(true_label)

            # Make prediction based on threshold
            pred = 1 if score >= (1 - self.threshold) else 0
            predictions.append(pred)

        if not scores:
            print("[ERROR] No valid embeddings extracted")
            return None

        # Convert to numpy arrays
        scores = np.array(scores)
        labels = np.array(labels)
        predictions = np.array(predictions)

        # Compute metrics
        accuracy = accuracy_score(labels, predictions)

        # Compute FAR and FRR
        fpr, tpr, thresholds = roc_curve(labels, scores)
        roc_auc = auc(fpr, tpr)

        # Find threshold that gives equal error rate
        fnr = 1 - tpr
        eer_threshold = thresholds[np.nanargmin(np.absolute(fnr - fpr))]

        # Compute FAR and FRR at EER threshold
        far_eer = fpr[np.nanargmin(np.absolute(fnr - fpr))]
        frr_eer = fnr[np.nanargmin(np.absolute(fnr - fpr))]

        # Compute FAR and FRR at current threshold
        current_threshold = 1 - self.threshold
        far_current = np.mean(scores[labels == 0] >= current_threshold)
        frr_current = np.mean(scores[labels == 1] < current_threshold)

        return {
            "accuracy": accuracy,
            "roc_auc": roc_auc,
            "far_eer": far_eer,
            "frr_eer": frr_eer,
            "far_current": far_current,
            "frr_current": frr_current,
            "eer_threshold": eer_threshold,
            "current_threshold": current_threshold,
            "scores": scores,
            "labels": labels,
            "fpr": fpr,
            "tpr": tpr,
            "thresholds": thresholds,
        }

    def compute_identification_metrics(self, test_images):
        """Compute top-1 identification accuracy"""
        print("[INFO] Computing identification metrics...")

        correct = 0
        total = 0

        for img_path in tqdm(test_images, desc="Processing identification"):
            # Extract true identity from path
            true_name = os.path.basename(os.path.dirname(img_path))

            # Extract face embedding
            query_emb = self.extract_face_embedding(img_path)
            if query_emb is None:
                continue

            # Find best match
            predicted_name, score = self.find_best_match(query_emb)

            if predicted_name == true_name:
                correct += 1
            total += 1

        accuracy = correct / total if total > 0 else 0
        return accuracy, correct, total

    def measure_latency_and_fps(self, num_tests=100):
        """Measure inference latency and FPS"""
        print("[INFO] Measuring latency and FPS...")

        # Get test images
        test_images = []
        for name, _ in self.gallery[:5]:  # Reduced from 10 to 5 identities
            person_dir = os.path.join(self.processed_dir, name)
            if os.path.exists(person_dir):
                image_files = [
                    f
                    for f in os.listdir(person_dir)
                    if f.endswith((".jpg", ".png", ".jpeg"))
                ]
                if image_files:
                    test_images.append(os.path.join(person_dir, image_files[0]))

        if not test_images:
            print("[ERROR] No test images found")
            return None

        latencies = []

        # Warm up
        for _ in range(5):
            img = cv2.imread(test_images[0])
            _ = self.model.get(img)

        # Measure latency
        for img_path in tqdm(test_images[:num_tests], desc="Measuring latency"):
            img = cv2.imread(img_path)
            if img is None:
                continue

            start_time = time.time()
            faces = self.model.get(img)
            end_time = time.time()

            if faces:
                latencies.append(end_time - start_time)

        if not latencies:
            print("[ERROR] No valid latency measurements")
            return None

        latencies = np.array(latencies)
        avg_latency = np.mean(latencies)
        std_latency = np.std(latencies)
        fps = 1.0 / avg_latency

        return {
            "avg_latency": avg_latency,
            "std_latency": std_latency,
            "fps": fps,
            "latencies": latencies,
        }

    def plot_roc_curve(self, metrics, save_path="roc_curve.png"):
        """Plot ROC curve"""
        plt.figure(figsize=(10, 8))
        plt.plot(
            metrics["fpr"],
            metrics["tpr"],
            label=f'ROC Curve (AUC = {metrics["roc_auc"]:.3f})',
        )
        plt.plot([0, 1], [0, 1], "k--", label="Random")
        plt.xlabel("False Positive Rate (FAR)")
        plt.ylabel("True Positive Rate (1 - FRR)")
        plt.title("ROC Curve for Face Recognition System")
        plt.legend()
        plt.grid(True)
        plt.savefig(save_path, dpi=300, bbox_inches="tight")
        plt.close()
        print(f"[INFO] ROC curve saved to {save_path}")

    def run_evaluation(self):
        """Run complete evaluation"""
        print("=" * 60)
        print("FACE RECOGNITION SYSTEM EVALUATION")
        print("=" * 60)

        results = {}

        # 1. Verification metrics
        print("\n1. VERIFICATION METRICS")
        print("-" * 30)
        pairs = self.generate_verification_pairs(num_pairs=100)  # Reduced from 500
        if pairs:
            verification_metrics = self.compute_verification_metrics(pairs)
            if verification_metrics:
                results["verification"] = verification_metrics
                print(f"Accuracy: {verification_metrics['accuracy']:.3f}")
                print(f"ROC AUC: {verification_metrics['roc_auc']:.3f}")
                print(f"FAR (EER): {verification_metrics['far_eer']:.3f}")
                print(f"FRR (EER): {verification_metrics['frr_eer']:.3f}")
                print(
                    f"FAR (current threshold): {verification_metrics['far_current']:.3f}"
                )
                print(
                    f"FRR (current threshold): {verification_metrics['frr_current']:.3f}"
                )

        # 2. Identification metrics
        print("\n2. IDENTIFICATION METRICS")
        print("-" * 30)
        test_images = []
        for name, _ in self.gallery[:20]:  # Reduced from 50 to 20 identities
            person_dir = os.path.join(self.processed_dir, name)
            if os.path.exists(person_dir):
                image_files = [
                    f
                    for f in os.listdir(person_dir)
                    if f.endswith((".jpg", ".png", ".jpeg"))
                ]
                if image_files:
                    test_images.append(os.path.join(person_dir, image_files[0]))

        if test_images:
            id_accuracy, correct, total = self.compute_identification_metrics(
                test_images
            )
            results["identification"] = {
                "accuracy": id_accuracy,
                "correct": correct,
                "total": total,
            }
            print(f"Top-1 Accuracy: {id_accuracy:.3f} ({correct}/{total})")

        # 3. Performance metrics
        print("\n3. PERFORMANCE METRICS")
        print("-" * 30)
        perf_metrics = self.measure_latency_and_fps(
            num_tests=20
        )  # Reduced from 50 to 20
        if perf_metrics:
            results["performance"] = perf_metrics
            print(f"Average Latency: {perf_metrics['avg_latency']*1000:.2f} ms")
            print(f"FPS: {perf_metrics['fps']:.2f}")
            print(f"Latency Std Dev: {perf_metrics['std_latency']*1000:.2f} ms")

        # 4. Plot ROC curve
        if "verification" in results:
            print("\n4. GENERATING PLOTS")
            print("-" * 30)
            self.plot_roc_curve(results["verification"])

        # 5. Summary
        print("\n" + "=" * 60)
        print("EVALUATION SUMMARY")
        print("=" * 60)

        if "verification" in results:
            print(f"Verification Accuracy: {results['verification']['accuracy']:.3f}")
            print(f"ROC AUC: {results['verification']['roc_auc']:.3f}")
            print(
                f"Equal Error Rate (FAR=FRR): {results['verification']['far_eer']:.3f}"
            )

        if "identification" in results:
            print(
                f"Top-1 Identification Accuracy: {results['identification']['accuracy']:.3f}"
            )

        if "performance" in results:
            print(
                f"Average Latency: {results['performance']['avg_latency']*1000:.2f} ms"
            )
            print(f"FPS: {results['performance']['fps']:.2f}")

        return results


def main():
    """Main evaluation function"""
    try:
        evaluator = FaceRecognitionEvaluator()
        results = evaluator.run_evaluation()

        # Save results to file
        import json

        with open("evaluation_results.json", "w") as f:
            # Convert numpy arrays to lists for JSON serialization
            json_results = {}
            for key, value in results.items():
                if isinstance(value, dict):
                    json_results[key] = {}
                    for k, v in value.items():
                        if isinstance(v, np.ndarray):
                            json_results[key][k] = v.tolist()
                        else:
                            json_results[key][k] = v
                else:
                    json_results[key] = value

            json.dump(json_results, f, indent=2)

        print(f"\n[INFO] Results saved to evaluation_results.json")

    except Exception as e:
        print(f"[ERROR] Evaluation failed: {e}")
        import traceback

        traceback.print_exc()


if __name__ == "__main__":
    main()
