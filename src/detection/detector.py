
from pathlib import Path
from ultralytics import YOLO


class ObjectDetector:

    def __init__(self, model_name="yolo26n.pt", confidence=0.25, device=0):
        self.model = YOLO(model_name)
        self.confidence = confidence
        self.device = device

    def get_images(self, image_directory="images"):
        """Find supported image files in a directory."""

        image_directory = Path(image_directory)

        supported_formats = {".png", ".jpg", ".jpeg", ".bmp", ".webp"}

        if not image_directory.exists():
            raise FileNotFoundError(
                f"Image directory not found: {image_directory}"
            )

        images = [
            path for path in image_directory.iterdir()
            if path.is_file() and path.suffix.lower() in supported_formats
        ]

        return sorted(images)

    def detect_images(self, images):
        """Run YOLO detection on multiple images."""

        if not images:
            print("No images found.")
            return []

        all_results = []

        for image_path in images:

            print(f"\nProcessing: {image_path.name}")

            results = self.model.predict(
                source=str(image_path),
                conf=self.confidence,
                device=self.device,
                save=True,
                project="outputs",
                name="image_detection",
                exist_ok=True
            )

            all_results.extend(results)

            for result in results:
                for box in result.boxes:

                    class_id = int(box.cls[0])
                    confidence = float(box.conf[0])
                    coordinates = box.xyxy[0].tolist()

                    print(
                        f"Object: {self.model.names[class_id]} | "
                        f"Confidence: {confidence:.2f} | "
                        f"Box: {coordinates}"
                    )

        return all_results
