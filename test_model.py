import os
import csv
import cv2
import numpy as np
import tensorflow as tf
from sklearn.metrics import accuracy_score, classification_report
from class_names import CLASS_NAMES
from preprocess import prepare_for_model

MODEL_PATH = os.path.join('model', 'traffic_sign_model.keras')
TEST_CSV = os.path.join('dataset', 'Test.csv')
DATASET_DIR = 'dataset'

def main():
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(f'Model file not found at {MODEL_PATH}')
    if not os.path.exists(TEST_CSV):
        raise FileNotFoundError(f'Test.csv not found at {TEST_CSV}')

    print(f'Loading model from {MODEL_PATH}...')
    model = tf.keras.models.load_model(MODEL_PATH)

    print('Reading test samples from Test.csv...')
    with open(TEST_CSV, mode='r', newline='', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        rows = list(reader)

    print(f'Total test samples in test set: {len(rows)}')

    # 1. Spot-check 10 diverse samples
    print('\n' + '=' * 75)
    print('SPOT CHECKS ON UNSEEN TEST IMAGES:')
    print('=' * 75)
    sample_indices = np.linspace(0, len(rows) - 1, 10, dtype=int)
    for idx in sample_indices:
        row = rows[idx]
        img_rel_path = row['Path']
        img_path = os.path.join(DATASET_DIR, img_rel_path)
        true_id = int(row['ClassId'])
        true_label = CLASS_NAMES[true_id]

        img = cv2.imread(img_path)
        if img is None:
            continue
        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        processed = prepare_for_model(rgb)
        preds = model.predict(processed, verbose=0)[0]
        pred_id = int(np.argmax(preds))
        pred_label = CLASS_NAMES[pred_id]
        conf = float(preds[pred_id]) * 100
        match = "✓ MATCH" if pred_id == true_id else "✗ MISMATCH"

        print(f"[{img_rel_path}] True: {true_label} | Pred: {pred_label} ({conf:.1f}%) | {match}")

    # 2. Batch evaluation over the full test set
    print('\n' + '=' * 75)
    print(f'EVALUATING FULL UNSEEN TEST SET ({len(rows)} IMAGES)...')
    print('=' * 75)

    batch_size = 256
    y_true = []
    y_pred = []

    batch_imgs = []
    batch_labels = []

    for i, row in enumerate(rows):
        img_path = os.path.join(DATASET_DIR, row['Path'])
        img = cv2.imread(img_path)
        if img is None:
            continue
        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img_resized = cv2.resize(rgb, (32, 32)).astype('float32') / 255.0
        batch_imgs.append(img_resized)
        batch_labels.append(int(row['ClassId']))

        if len(batch_imgs) == batch_size or i == len(rows) - 1:
            preds = model.predict_on_batch(np.array(batch_imgs))
            y_pred.extend(np.argmax(preds, axis=1).tolist())
            y_true.extend(batch_labels)
            batch_imgs = []
            batch_labels = []
            if (i + 1) % 2560 == 0 or i == len(rows) - 1:
                print(f"Processed {i + 1}/{len(rows)} test images...")

    y_true = np.array(y_true)
    y_pred = np.array(y_pred)
    acc = accuracy_score(y_true, y_pred) * 100

    print('\n' + '=' * 75)
    print(f'TEST SET EVALUATION SUMMARY')
    print('=' * 75)
    print(f'Total Evaluated: {len(y_true)} test images')
    print(f'Overall Test Accuracy: {acc:.2f}%')
    print('=' * 75)

    report = classification_report(y_true, y_pred, target_names=CLASS_NAMES, digits=4, zero_division=0)
    with open(os.path.join('model', 'test_set_report.txt'), 'w', encoding='utf-8') as f:
        f.write(f"Test Accuracy: {acc:.2f}%\n\n" + report)
    print(f'Detailed test report saved to model/test_set_report.txt')

if __name__ == '__main__':
    main()
