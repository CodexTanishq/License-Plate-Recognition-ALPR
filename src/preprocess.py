import numpy as np
import cv2
import config

def clean_image(image_path):
    img = cv2.imread(image_path)
    if img is None:
        raise FileNotFoundError(f"Could not read image at {image_path}")

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    
    # Blur to remove noise
    blur = cv2.GaussianBlur(gray, config.BLUR_KERNEL_SIZE, 0)
    
    # EMNIST images have white character on black background
    imgBinary = cv2.adaptiveThreshold(
        blur, 
        255, 
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C, 
        cv2.THRESH_BINARY_INV, 
        11,
        2    
    )

    # dilation to connect any broken lines in the characters
    kernel = np.ones(config.DIALATION_KERNEL_SIZE, np.uint8)
    imgBinary = cv2.dilate(imgBinary, kernel, iterations=config.DIALATION_ITERATIONS)

    return img, imgBinary