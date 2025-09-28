import cv2
from ultralytics import YOLO

# Load model
model = YOLO("yolov8x.pt")

# Target object
target_object = "bottle"

# Load video
cap = cv2.VideoCapture("sample3.mp4")
width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

# Describe object position
def describe_position(x, y, width, height):
    x_ratio = x / width
    y_ratio = y / height

    pos_x = "left" if x_ratio < 0.33 else "right" if x_ratio > 0.66 else "center"
    pos_y = "top" if y_ratio < 0.33 else "bottom" if y_ratio > 0.66 else "center"

    if pos_x == "center" and pos_y == "center":
        return "in the center"
    return f"on the {pos_y}-{pos_x}"

# Start scanning frames
while True:
    ret, frame = cap.read()
    if not ret:
        print("🚫 Object not found in video.")
        break

    results = model(frame)[0]

    for box in results.boxes:
        conf = float(box.conf[0])
        cls_id = int(box.cls[0])
        label = model.names[cls_id]

        if label == target_object and conf >= 0.5:
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            cx, cy = int((x1 + x2) / 2), int((y1 + y2) / 2)
            position = describe_position(cx, cy, width, height)
            print(f"\n📍 {label.capitalize()} is {position}.")
            cap.release()
            exit()

cap.release()
