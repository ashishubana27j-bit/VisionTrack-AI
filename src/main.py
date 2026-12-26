
from detection.detector import ObjectDetector


def main():

    detector = ObjectDetector(
        model_name="yolo26n.pt",
        confidence=0.25,
        device=0
    )

 #   images = detector.get_images("images")

   # print(f"Total images found: {len(images)}")

   # results = detector.detect_images(images)SSS

    #print(f"\nDetection completed!")
   # print(f"Images processed: {len(results)}")
    
   # detector.detect_video("videos/test_video.mp4")
   
    detector.track_video("videos/test_2.mp4")


if __name__ == "__main__":
    main()
