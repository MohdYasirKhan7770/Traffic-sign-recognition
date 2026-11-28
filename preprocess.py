import cv2
import numpy as np

IMAGE_SIZE = 32

def preprocess_image(image):
    """Resize a BGR/RGB-like image to 32x32 and normalize to [0, 1]."""
    if image is None:
        raise ValueError('Image could not be loaded.')
    image = cv2.resize(image, (IMAGE_SIZE, IMAGE_SIZE))
    image = image.astype('float32') / 255.0
    return image

def prepare_for_model(image):
    return np.expand_dims(preprocess_image(image), axis=0)
