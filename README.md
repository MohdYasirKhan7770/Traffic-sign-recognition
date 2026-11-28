# Traffic Sign Recognition

A beginner-friendly Computer Vision project that classifies traffic signs using a CNN trained on the GTSRB dataset. It supports still images, video files, and a webcam stream.

## Important limitation
This project is a **classifier**, not a full road-scene object detector. For webcam/video, place one traffic sign inside the center box. A future YOLO version can automatically locate multiple signs in a full road scene.

## Project structure
```
Traffic-Sign-Recognition/
  dataset/
    Train/
      0/
      1/
      ...
      42/
  model/
  class_names.py
  download_dataset.py
  preprocess.py
  train.py
  evaluate.py
  predict_image.py
  video_detection.py
  gui.py
  requirements.txt
```

## 1. Python
Recommended: Python 3.10 or 3.11.

## 2. Create and activate a virtual environment (Windows)
```
python -m venv venv
venv\\Scripts\\activate
```

## 3. Install dependencies
```
pip install -r requirements.txt
```

## 4. Get GTSRB
With KaggleHub installed from `requirements.txt`, download the Kaggle dataset and copy its training images into the expected project folder:
```
python download_dataset.py
```
The script downloads the latest version of **GTSRB (German Traffic Sign Recognition Benchmark)** and places the training folders at:
```
dataset/Train/0/
dataset/Train/1/
...
dataset/Train/42/
```
Each class folder contains its sign images. The script will stop rather than overwrite an existing `dataset/Train` folder.
Training loads class folders in numeric ID order so predictions match the labels in `class_names.py`.

## 5. Train
From the project root:
```
python train.py
```
The best model is saved as:
```
model/traffic_sign_model.keras
```
Training also creates `accuracy.png`, `loss.png`, and `training_history.json`.

## 6. Evaluate
```
python evaluate.py
```
This creates a classification report and confusion matrix in `model/`.

## 7. Predict one image
```
python predict_image.py path/to/sign.jpg
```

## 8. Webcam
```
python video_detection.py
```
Put the traffic sign inside the center square. Press `q` to exit.

## 9. Video file
```
python video_detection.py --video path/to/video.mp4
```

## 10. GUI
```
python gui.py
```
The GUI supports image upload, video upload, and webcam input.

## ML pipeline
Image -> resize to 32x32 -> normalize -> CNN -> 43 Softmax probabilities -> highest probability class.

## CNN
The model uses Conv2D feature extractors, Batch Normalization, Max Pooling, Dropout, a Dense layer, and a 43-class Softmax output. Training uses Adam and sparse categorical cross-entropy.

## Notes for viva
- CNN learns visual features such as edges, shapes, colors, and sign patterns.
- Max pooling reduces spatial dimensions while preserving useful features.
- Dropout reduces overfitting.
- Softmax converts output scores into probabilities across 43 classes.
- The predicted class is the class with the highest probability.
- Accuracy measures the fraction of correct classifications.
- A confusion matrix shows which classes the model confuses with one another.

## Next upgrade
For recognition in unrestricted road scenes, train a YOLO object detector so the system first finds traffic-sign bounding boxes and then labels them.
