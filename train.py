import os
import json
import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow.keras import layers, models, callbacks
from class_names import CLASS_IDS

IMG_SIZE = (32, 32)
BATCH_SIZE = 64
EPOCHS = 20
DATASET_DIR = os.path.join('dataset', 'Train')
MODEL_DIR = 'model'
MODEL_PATH = os.path.join(MODEL_DIR, 'traffic_sign_model.keras')


def build_model(num_classes=43):
    model = models.Sequential([
        layers.Input(shape=(32, 32, 3)),
        layers.Conv2D(32, 3, padding='same', activation='relu'),
        layers.BatchNormalization(),
        layers.Conv2D(32, 3, activation='relu'),
        layers.MaxPooling2D(),
        layers.Dropout(0.20),
        layers.Conv2D(64, 3, padding='same', activation='relu'),
        layers.BatchNormalization(),
        layers.Conv2D(64, 3, activation='relu'),
        layers.MaxPooling2D(),
        layers.Dropout(0.25),
        layers.Conv2D(128, 3, padding='same', activation='relu'),
        layers.MaxPooling2D(),
        layers.Flatten(),
        layers.Dense(256, activation='relu'),
        layers.Dropout(0.40),
        layers.Dense(num_classes, activation='softmax')
    ])
    model.compile(
        optimizer='adam',
        loss='sparse_categorical_crossentropy',
        metrics=['accuracy']
    )
    return model


def main():
    if not os.path.isdir(DATASET_DIR):
        raise FileNotFoundError(
            'Dataset not found. Put the GTSRB training folders at dataset/Train/0 ... dataset/Train/42. '
            'See README.md for setup.'
        )

    os.makedirs(MODEL_DIR, exist_ok=True)
    train_ds = tf.keras.utils.image_dataset_from_directory(
        DATASET_DIR,
        validation_split=0.20,
        subset='training',
        seed=42,
        image_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        label_mode='int',
        class_names=CLASS_IDS
    )
    val_ds = tf.keras.utils.image_dataset_from_directory(
        DATASET_DIR,
        validation_split=0.20,
        subset='validation',
        seed=42,
        image_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        label_mode='int',
        class_names=CLASS_IDS
    )

    normalization = layers.Rescaling(1./255)
    augmentation = models.Sequential([
        layers.RandomRotation(0.05),
        layers.RandomZoom(0.08),
        layers.RandomTranslation(0.05, 0.05),
        layers.RandomContrast(0.10),
    ])

    autotune = tf.data.AUTOTUNE
    train_ds = train_ds.map(lambda x, y: (augmentation(normalization(x), training=True), y), num_parallel_calls=autotune)
    val_ds = val_ds.map(lambda x, y: (normalization(x), y), num_parallel_calls=autotune)
    train_ds = train_ds.prefetch(autotune)
    val_ds = val_ds.prefetch(autotune)

    model = build_model(len(CLASS_IDS))
    model.summary()

    cbs = [
        callbacks.EarlyStopping(monitor='val_accuracy', patience=5, restore_best_weights=True),
        callbacks.ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=2),
        callbacks.ModelCheckpoint(MODEL_PATH, monitor='val_accuracy', save_best_only=True)
    ]

    history = model.fit(train_ds, validation_data=val_ds, epochs=EPOCHS, callbacks=cbs)
    model.save(MODEL_PATH)

    with open(os.path.join(MODEL_DIR, 'training_history.json'), 'w') as f:
        json.dump({k: [float(v) for v in vals] for k, vals in history.history.items()}, f, indent=2)

    plt.figure(figsize=(8, 5))
    plt.plot(history.history['accuracy'], label='Train Accuracy')
    plt.plot(history.history['val_accuracy'], label='Validation Accuracy')
    plt.xlabel('Epoch')
    plt.ylabel('Accuracy')
    plt.title('Training Accuracy')
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(MODEL_DIR, 'accuracy.png'), dpi=160)
    plt.close()

    plt.figure(figsize=(8, 5))
    plt.plot(history.history['loss'], label='Train Loss')
    plt.plot(history.history['val_loss'], label='Validation Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.title('Training Loss')
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(MODEL_DIR, 'loss.png'), dpi=160)
    plt.close()

    print(f'\nTraining complete. Model saved to: {MODEL_PATH}')

if __name__ == '__main__':
    main()
