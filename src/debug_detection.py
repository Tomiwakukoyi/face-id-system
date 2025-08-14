import cv2
import numpy as np
import os
from insightface.app import FaceAnalysis
import matplotlib.pyplot as plt

# Initialize the model
print("[INFO] Initializing face detection model...")
model = FaceAnalysis(
    name="buffalo_l",
    providers=["CPUExecutionProvider"],
    allowed_modules=["detection", "recognition"],
)
model.prepare(ctx_id=0, det_size=(640, 640))


def test_single_image(img_path):
    """Test face detection on a single image with detailed debugging"""
    print(f"\n{'='*50}")
    print(f"Testing: {img_path}")
    print(f"{'='*50}")

    # Read image
    img = cv2.imread(img_path)
    if img is None:
        print("❌ Failed to read image")
        return False

    print(f"📊 Image info:")
    print(f"   Shape: {img.shape}")
    print(f"   Data type: {img.dtype}")
    print(f"   Min/Max values: {img.min()}/{img.max()}")
    print(f"   Size: {img.shape[1]}x{img.shape[0]} pixels")

    # Check if image is too small
    if img.shape[0] < 50 or img.shape[1] < 50:
        print("⚠️  Image is very small, might be hard to detect faces")

    # Try different detection approaches
    approaches = [
        ("Original BGR", img),
        ("RGB converted", cv2.cvtColor(img, cv2.COLOR_BGR2RGB)),
        ("Resized 224x224", cv2.resize(img, (224, 224))),
        ("Resized 512x512", cv2.resize(img, (512, 512))),
    ]

    for approach_name, test_img in approaches:
        print(f"\n🔍 Trying: {approach_name}")
        try:
            faces = model.get(test_img)
            print(f"   ✅ Detected {len(faces)} faces")
            if faces:
                for i, face in enumerate(faces):
                    print(
                        f"   Face {i+1}: confidence={face.det_score:.3f}, bbox={face.bbox}"
                    )
                return True
        except Exception as e:
            print(f"   ❌ Error: {e}")

    print("❌ No faces detected with any approach")
    return False


def test_specific_categories():
    """Test specific categories: CelebA and volunteer images"""
    processed_dir = "data/processed"

    # Test categories
    test_categories = {
        "CelebA": "CelebA",
        "Volunteers": ["Tomiwa", "tomiwa"],  # Try both cases
    }

    results = {}

    for category_name, search_terms in test_categories.items():
        print(f"\n{'='*60}")
        print(f"🧪 TESTING CATEGORY: {category_name}")
        print(f"{'='*60}")

        if isinstance(search_terms, str):
            search_terms = [search_terms]

        category_images = []

        # Find matching directories
        for term in search_terms:
            for person in os.listdir(processed_dir):
                if term.lower() in person.lower():
                    person_dir = os.path.join(processed_dir, person)
                    if os.path.isdir(person_dir):
                        print(f"📁 Found directory: {person}")
                        # Get first few images from this person
                        for img_file in os.listdir(person_dir)[
                            :3
                        ]:  # Test first 3 images
                            category_images.append(os.path.join(person_dir, img_file))

        if not category_images:
            print(f"❌ No images found for {category_name}")
            results[category_name] = {"successful": 0, "failed": 0, "total": 0}
            continue

        print(f"📸 Testing {len(category_images)} images from {category_name}...")

        successful = 0
        failed = 0

        for img_path in category_images:
            if test_single_image(img_path):
                successful += 1
            else:
                failed += 1

        results[category_name] = {
            "successful": successful,
            "failed": failed,
            "total": len(category_images),
        }

        success_rate = (
            (successful / len(category_images)) * 100 if category_images else 0
        )
        print(
            f"\n📊 {category_name} Results: {successful}/{len(category_images)} ({success_rate:.1f}%)"
        )

    return results


def main():
    print("🎯 Testing specific categories: CelebA and Volunteer images")

    results = test_specific_categories()

    print(f"\n{'='*60}")
    print(f"📈 FINAL SUMMARY")
    print(f"{'='*60}")

    total_successful = 0
    total_failed = 0
    total_images = 0

    for category, stats in results.items():
        print(
            f"{category}: {stats['successful']}/{stats['total']} ({stats['successful']/stats['total']*100:.1f}% success)"
        )
        total_successful += stats["successful"]
        total_failed += stats["failed"]
        total_images += stats["total"]

    if total_images > 0:
        overall_rate = (total_successful / total_images) * 100
        print(
            f"\nOverall: {total_successful}/{total_images} ({overall_rate:.1f}% success)"
        )

        if overall_rate < 50:
            print("\n⚠️  Low success rate detected. Possible issues:")
            print("   - Images may be too small or low quality")
            print("   - Faces may be occluded or at extreme angles")
            print("   - Images may not be properly aligned")
            print("   - Consider checking the original raw images")


if __name__ == "__main__":
    main()
