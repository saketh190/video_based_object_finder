import fiftyone.zoo as foz
import fiftyone.types as fot  

# Define your custom dataset folder
custom_dir = "D:/Image_detection/photos"

# Load and download images
dataset = foz.load_zoo_dataset(
    "open-images-v6",
    split="train",
    label_types=["detections"],
    classes=["Mobile phone"],
    max_samples=100,
    dataset_name="phone_images_custom"
)

# Export just the raw images to your custom folder
dataset.export(
    export_dir=custom_dir,
    dataset_type=fot.ImageDirectory  # <-- Correct way to refer to type
)
