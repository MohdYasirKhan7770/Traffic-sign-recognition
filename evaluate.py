import os
import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf
from sklearn.metrics import confusion_matrix, classification_report, ConfusionMatrixDisplay
from class_names import CLASS_IDS, CLASS_NAMES

DATASET_DIR = os.path.join('dataset', 'Train')
MODEL_PATH = os.path.join('model', 'traffic_sign_model.keras')

def main():
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError('Run python train.py first.')
    if not os.path.isdir(DATASET_DIR):
        raise FileNotFoundError('dataset/Train not found.')

    ds = tf.keras.utils.image_dataset_from_directory(
        DATASET_DIR, validation_split=0.20, subset='validation', seed=42,
        image_size=(32, 32), batch_size=64, shuffle=True, label_mode='int',
        class_names=CLASS_IDS
    )
    model = tf.keras.models.load_model(MODEL_PATH)

    y_true_list = []
    y_pred_list = []
    print('Evaluating batches...')
    for x_batch, y_batch in ds:
        preds = model.predict_on_batch(x_batch / 255.0)
        y_pred_list.extend(np.argmax(preds, axis=1))
        y_true_list.extend(y_batch.numpy())

    y_true = np.array(y_true_list)
    y_pred = np.array(y_pred_list)

    class_ids = range(len(CLASS_IDS))
    report = classification_report(
        y_true, y_pred, labels=class_ids, target_names=CLASS_NAMES, zero_division=0
    )
    print(report)
    with open(os.path.join('model', 'classification_report.txt'), 'w') as f:
        f.write(report)

    cm = confusion_matrix(y_true, y_pred, labels=class_ids)
    fig, ax = plt.subplots(figsize=(18, 18))
    ConfusionMatrixDisplay(cm).plot(ax=ax, include_values=False, cmap='Blues', colorbar=False)
    ax.set_title('GTSRB Confusion Matrix')
    fig.tight_layout()
    fig.savefig(os.path.join('model', 'confusion_matrix.png'), dpi=160)
    plt.close(fig)
    print('Evaluation files saved in model/.')

if __name__ == '__main__':
    main()
