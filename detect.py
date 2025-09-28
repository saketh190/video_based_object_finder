from ultralytics import YOLO

model = YOLO("yolov8x.pt")

# Inference on an image
results = model("image.png")[0]

# Show image with detections
results.show()

# Print results
print("Detected objects:")
for box in results.boxes:
    cls_id = int(box.cls[0])
    print(f" - {model.names[cls_id]}")
