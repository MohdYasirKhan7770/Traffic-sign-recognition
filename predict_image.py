import os
import argparse
import cv2
import numpy as np
import tensorflow as tf
from class_names import CLASS_NAMES
from preprocess import prepare_for_model

MODEL_PATH = os.path.join('model', 'traffic_sign_model.keras')

def load_model():
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError('Trained model not found. Run: python train.py')
    return tf.keras.models.load_model(MODEL_PATH)

def predict(model, image):
    rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    probs = model.predict(prepare_for_model(rgb), verbose=0)[0]
    idx = int(np.argmax(probs))
    return idx, CLASS_NAMES[idx], float(probs[idx])

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('image', help='Path to a traffic-sign image')
    args = parser.parse_args()
    image = cv2.imread(args.image)
    if image is None:
        raise FileNotFoundError(f'Could not read image: {args.image}')
    model = load_model()
    idx, label, confidence = predict(model, image)
    print(f'Class ID: {idx}')
    print(f'Prediction: {label}')
    print(f'Confidence: {confidence * 100:.2f}%')

if __name__ == '__main__':
    main()
