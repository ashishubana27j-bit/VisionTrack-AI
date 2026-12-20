from ultralytics import YOLO
from pathlib import Path
import torch

#check cuda availability
print("Cuda Available:",torch.cuda.is_available())

#load yolo model
model= YOLO("yolo26n.pt")

#image path
image_path=Path("images/test_image.png")

#run prediction model 
results= model.predict(
        source=str(image_path),
        conf=0.25,
        device=0,
        save=True,
        project="outputs",
        name="first_detection"
        )

#Display detected object 
for result in results:
    for box in result.boxes:
        class_id= int(box.cls[0])
        confidence=float(box.conf[0])
        
        print(
            f"Object: {model.names[class_id]} | "
            f"Confidence: {confidence:.2f}"
        )
        
print("Detection completed!")