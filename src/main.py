
from detection.detector import ObjectDetector


def main():

    detector = ObjectDetector(
        model_name="yolo26n.pt",
        confidence=0.25,
        device=0
    )

    images = detector.get_images("images")

    print(f"Total images found: {len(images)}")

    results = detector.detect_images(images)

    print(f"\nDetection completed!")
    print(f"Images processed: {len(results)}")


if __name__ == "__main__":
    main()
