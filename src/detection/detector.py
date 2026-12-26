
from pathlib import Path
from ultralytics import YOLO
import cv2
import time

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


    def detect_video(self, video_path):

        

        video_path = Path(video_path)

        if not video_path.exists():
            raise FileNotFoundError(f"Video not found: {video_path}")

        cap = cv2.VideoCapture(str(video_path))

        if not cap.isOpened():
            raise RuntimeError("Could not open video.")

        fps = cap.get(cv2.CAP_PROP_FPS)
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

        output_dir = Path("outputs")
        output_dir.mkdir(parents=True, exist_ok=True)

        output_path = output_dir / f"{video_path.stem}_detected.mp4"

        fourcc = cv2.VideoWriter_fourcc(*"mp4v")

        writer = cv2.VideoWriter(
            str(output_path),
            fourcc,
            fps if fps > 0 else 30,
            (width, height)
        )

        frame_count = 0
        total_inference_time = 0.0

        try:
            while True:

                success, frame = cap.read()

                if not success:
                    break

                start_time = time.perf_counter()

                results = self.model.predict(
                    source=frame,
                    conf=self.confidence,
                    device=self.device,
                    verbose=False
                )

                inference_time = time.perf_counter() - start_time
                total_inference_time += inference_time

                annotated_frame = results[0].plot()

                frame_count += 1

                writer.write(annotated_frame)

                cv2.imshow("VisionTrack AI - Video Detection", annotated_frame)

                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break

        finally:
            cap.release()
            writer.release()
            cv2.destroyAllWindows()

        average_inference_ms = (
            total_inference_time / frame_count * 1000
            if frame_count else 0
        )

        print(f"Frames processed: {frame_count}")
        print(f"Average inference time: {average_inference_ms:.2f} ms")
        print(f"Output saved: {output_path}")
