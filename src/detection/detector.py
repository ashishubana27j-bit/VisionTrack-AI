
from pathlib import Path
from ultralytics import YOLO
import cv2
import time
import torch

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

    def synchronize_gpu(self):
        if torch.cuda.is_available() and str(self.device).lower() != "cpu":
            torch.cuda.synchronize()
            
        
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
        processing_start = time.perf_counter()
        
        
        try:
            while True:

                success, frame = cap.read()

                if not success:
                    break

                self.synchronize_gpu()

                start_time = time.perf_counter()

                results = self.model.predict(
                    source=frame,
                    conf=self.confidence,
                    device=self.device,
                    verbose=False
                )
                self.synchronize_gpu()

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

        processing_time = time.perf_counter() - processing_start

        average_inference_ms = (
            (total_inference_time / frame_count) * 1000
            if frame_count else 0
        )

        inference_fps = (
            1 / (total_inference_time / frame_count)
            if frame_count and total_inference_time > 0 else 0
        )

        processing_fps = (
            frame_count / processing_time
            if processing_time > 0 else 0
        )

        print("\n--- VisionTrack AI Performance ---")
        print(f"Frames processed: {frame_count}")
        print(f"Average inference latency: {average_inference_ms:.2f} ms")
        print(f"Inference FPS: {inference_fps:.2f}")
        print(f"Processing FPS: {processing_fps:.2f}")

       
    def track_video(self, video_path):

            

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

            output_path = output_dir / f"{video_path.stem}_Trackdetected.mp4"

            fourcc = cv2.VideoWriter_fourcc(*"mp4v")

            writer = cv2.VideoWriter(
                str(output_path),
                fourcc,
                fps if fps > 0 else 30,
                (width, height)
            )

            frame_count = 0
            total_inference_time = 0.0
            processing_start = time.perf_counter()
            
            vehicle_ids = set()
            
            line_y = height // 2
            
            dead_zone=30
            upper_boundary=line_y -dead_zone
            lower_boundary =line_y+ dead_zone

            previous_positions = {}

            crossed_down_ids = set()
            crossed_up_ids = set()
            
            vehicle_states = {
                                1: "above",
                                2: "below",
                                3: "inside"
                             }

            vehicle_classes = {
                "car",
                "motorcycle",
                "bus",
                "truck"
            }
            try:
                while True:

                    success, frame = cap.read()

                    if not success:
                        break

                    self.synchronize_gpu()

                    start_time = time.perf_counter()
                    results = self.model.track(
                        source=frame,
                        conf=0.1,
                        device=self.device,
                        tracker="bytetrack.yaml",
                        persist=True,
                        verbose=False
                    )
                    self.synchronize_gpu()

                    inference_time = time.perf_counter() - start_time
                    total_inference_time += inference_time
                    result = results[0]

                    if result.boxes.id is not None:

                        track_ids = result.boxes.id.int().cpu().tolist()

                        for box, track_id in zip(result.boxes, track_ids):

                            class_id = int(box.cls[0])
                            confidence = float(box.conf[0])

                            class_name = self.model.names[class_id]
                            
                            if class_name not in vehicle_classes:
                                continue
                            
                            #get bounding box cneter 
                            x,y, x1 , y1 = (box.xyxy[0].tolist())
                            
                            current_y= int(y1)

                            # #check wheter previous position exsit
                            # if track_id in previous_positions:
                                
                            #     previous_y= previous_positions[track_id]
                                
                            #     #downword crossing 
                            #     if previous_y < upper_boundary and current_y > lower_boundary:
                            #         crossed_down_ids.add(track_id)
                            #     #upword crossing 
                            #     if previous_y > lower_boundary and current_y < upper_boundary:
                            #         crossed_up_ids.add(track_id)
                            
                            # adding the state machine to make realiable counting 
                            if current_y < upper_boundary:
                                current_state = "above"

                            elif current_y > lower_boundary:
                                current_state = "below"

                            else:
                                current_state = "inside"

                            previous_state = vehicle_states.get(track_id)

                            if previous_state == "above" and current_state == "below":
                                crossed_down_ids.add(track_id)

                            elif previous_state == "below" and current_state == "above":
                                crossed_up_ids.add(track_id)

                            if current_state != "inside":
                                vehicle_states[track_id] = current_state
                                    
                        previous_positions[track_id]=current_y
                                
                           
                        annotated_frame = results[0].plot()
                        cv2.line(
                                annotated_frame,
                                    (0, line_y),
                                    (width, line_y),
                                    (0, 255, 255),
                                    2
                                )

                    frame_count += 1

                    writer.write(annotated_frame)

                    cv2.imshow("VisionTrack AI - Video Detection", annotated_frame)

                    if cv2.waitKey(1) & 0xFF == ord("q"):
                        break

            finally:
                cap.release()
                writer.release()
                cv2.destroyAllWindows()

            processing_time = time.perf_counter() - processing_start

            average_inference_ms = (
                (total_inference_time / frame_count) * 1000
                if frame_count else 0
            )

            inference_fps = (
                1 / (total_inference_time / frame_count)
                if frame_count and total_inference_time > 0 else 0
            )

            processing_fps = (
                frame_count / processing_time
                if processing_time > 0 else 0
            )

            print("\n--- VisionTrack AI Line Crossing Analytics ---")

            print(f"Downward crossings: {len(crossed_down_ids)}")

            print(f"Upward crossings: {len(crossed_up_ids)}")

            print(
                f"Total crossings: "
                f"{len(crossed_down_ids) + len(crossed_up_ids)}"
            )
