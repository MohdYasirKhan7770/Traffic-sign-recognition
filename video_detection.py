import os
import argparse
import cv2
import numpy as np
import tensorflow as tf
from class_names import CLASS_NAMES
from preprocess import prepare_for_model

MODEL_PATH = os.path.join('model', 'traffic_sign_model.keras')

def main():
    parser = argparse.ArgumentParser(description='Traffic sign recognition on webcam/video.')
    parser.add_argument('--video', default=None, help='Video path. Omit for webcam.')
    args = parser.parse_args()

    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError('Trained model not found. Run: python train.py')
    model = tf.keras.models.load_model(MODEL_PATH)
    cap = cv2.VideoCapture(args.video if args.video else 0)
    if not cap.isOpened():
        raise RuntimeError('Could not open video source.')

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        h, w = frame.shape[:2]
        size = int(min(h, w) * 0.55)
        x1, y1 = (w - size)//2, (h - size)//2
        roi = frame[y1:y1+size, x1:x1+size]
        rgb = cv2.cvtColor(roi, cv2.COLOR_BGR2RGB)
        probs = model.predict(prepare_for_model(rgb), verbose=0)[0]
        idx = int(np.argmax(probs))
        conf = float(probs[idx])
        label = CLASS_NAMES[idx]

        cv2.rectangle(frame, (x1, y1), (x1+size, y1+size), (255, 255, 255), 2)
        text = f'{label} | {conf*100:.1f}%'
        cv2.putText(frame, text, (20, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255,255,255), 2)
        cv2.putText(frame, 'Place sign inside the box | Q = quit', (20, h-20), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255,255,255), 1)
        cv2.imshow('Traffic Sign Recognition', frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
    cap.release()
    cv2.destroyAllWindows()

if __name__ == '__main__':
    main()
