import cv2
import numpy as np

def preprocess_image(image_path, target_size=(224, 224)):
    """
    Prepares an image for model prediction.
    - Reads the image
    - Resizes to target size
    - Normalizes pixel values to [0, 1]
    """
    img = cv2.imread(image_path)
    if img is None:
        raise ValueError(f"Could not read image at {image_path}")
    
    # Convert BGR (OpenCV default) to RGB
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    
    # Resize
    img = cv2.resize(img, target_size)
    
    # Normalize
    img = img.astype('float32') / 255.0
    
    return img
