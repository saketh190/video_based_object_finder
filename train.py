from ultralytics import YOLO

model = YOLO("yolov8n.pt")  # 🔁 Switch to YOLOv8n (nano version)

model.train(
    data="data.yaml",
    epochs=30,
    imgsz=416,     # 🔁 Reduce image size
    batch=4,       # 🔁 Lower batch size to reduce RAM usage
    name="phone_detector_light"
)
