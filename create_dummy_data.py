import os
import numpy as np
import cv2

def create_dummy_data():
    base_dir = 'dataset'
    defective_dir = os.path.join(base_dir, 'defective')
    non_defective_dir = os.path.join(base_dir, 'non_defective')

    os.makedirs(defective_dir, exist_ok=True)
    os.makedirs(non_defective_dir, exist_ok=True)

    # Generate 10 defective images
    for i in range(10):
        img = np.random.randint(0, 100, (224, 224, 3), dtype=np.uint8)
        # Add a "defect" (bright spot)
        cv2.circle(img, (112, 112), 35, (255, 255, 255), -1)
        cv2.imwrite(os.path.join(defective_dir, f'defective_{i}.jpg'), img)

    # Generate 10 non-defective images
    for i in range(10):
        img = np.random.randint(0, 50, (224, 224, 3), dtype=np.uint8)
        cv2.imwrite(os.path.join(non_defective_dir, f'non_defective_{i}.jpg'), img)

if __name__ == '__main__':
    create_dummy_data()
    print("Dummy dataset created successfully.")
