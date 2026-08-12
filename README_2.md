# Face Recognition System (LFW Dataset)

A face recognition pipeline built with **MTCNN** for face detection, a pretrained **EfficientNet-Lite0** feature extractor (via TensorFlow Hub) for face embeddings, and a **Support Vector Machine (SVM)** classifier for identity prediction. The system is trained and evaluated on the **Labeled Faces in the Wild (LFW)** dataset.

## Overview

This project implements an end-to-end face recognition workflow:

1. **Face detection** – MTCNN locates and crops the face region from an input image.
2. **Feature extraction** – The cropped face is resized to 160x160, normalized, and passed through a pretrained EfficientNet-Lite0 model to produce a fixed-length embedding vector.
3. **Classification** – A linear-kernel SVM is trained on the embeddings to recognize individual identities.
4. **Inference/demo** – A separate demo class loads the saved model and predicts the identity of new/unseen images, drawing a bounding box around the detected face.

## Dataset

- **Source**: LFW ("Labeled Faces in the Wild") people dataset, loaded via `sklearn.datasets.fetch_lfw_people`.
- **Filtering**: Only individuals with at least 5 images are included (`min_faces_per_person=5`).
- **Sampling**: Up to 20 images per person are used for training/evaluation (`max_samples_per_person=20`).
- **Split**: 80% train / 20% test (`train_test_split`, `random_state=42`).

## Project Structure

```
.
├── Facialrecgnition.ipynb   # Main notebook (training + demo)
├── README.md                # Project documentation
└── face_recognition_model.pkl   # Saved model (classifier + label encoder), generated after training
```

## Pipeline Details

### 1. `FaceRecognitionSystem` (training)
- Detects a face in each image using **MTCNN**.
- Crops and resizes the face to `160x160`.
- Normalizes pixel values to `[-1, 1]`.
- Extracts a feature embedding using `EfficientNet-Lite0` (`tfhub.dev/tensorflow/efficientnet/lite0/feature-vector/2`).
- Trains an `SVC(kernel="linear", C=0.1, probability=True)` classifier on the resulting embeddings.
- Saves the trained classifier and label encoder to a `.pkl` file (on Google Drive, in the original Colab notebook).

### 2. `FaceRecognitionDemo` (inference)
- Loads the saved `.pkl` model.
- Runs the same detection → crop → normalize → embed pipeline on a new image.
- Predicts the identity using `predict_proba` and returns the predicted name, confidence score, and face bounding box.
- Includes helper functions to sample random test images and visualize predictions with bounding boxes.

## Requirements

```
tensorflow
tensorflow_hub
mtcnn
scikit-learn
opencv-python
numpy
matplotlib
tqdm
```

Install with:

```bash
pip install tensorflow mtcnn scikit-learn tensorflow_hub opencv-python numpy matplotlib tqdm
```

> **Note**: The notebook was originally written for **Google Colab** and mounts Google Drive (`/content/drive`) to save/load the trained model. If running locally, replace the Drive mount and paths with a local directory.

## How to Run

1. **Install dependencies** (see above).
2. **Load the dataset** – the notebook downloads LFW automatically via `fetch_lfw_people` and writes images to `/content/lfw`.
3. **Train the model**:
   ```python
   face_system = FaceRecognitionSystem()
   face_system.process_dataset('/content/lfw', max_samples_per_person=20)
   results = face_system.train_classifier()
   ```
4. **Save the model** (done automatically in the training cell) to `face_recognition_model.pkl`.
5. **Run inference/demo**:
   ```python
   demo_system = FaceRecognitionDemo('face_recognition_model.pkl')
   name, confidence, face_box = demo_system.predict(image)
   ```

## Results

On the held-out test split (826 samples), the trained SVM classifier achieved:

- **Accuracy**: ~24%
- Performance varies significantly by identity, largely due to class imbalance in LFW (many people have only 1–5 images) and the small per-class sample size after filtering.

## Limitations & Future Improvements

- **Class imbalance**: Many identities have very few images, which hurts SVM performance on rare classes. Using a more balanced subset or data augmentation could help.
- **Embedding model**: EfficientNet-Lite0 is a general-purpose feature extractor, not trained specifically for face verification. Swapping in a dedicated face-embedding model (e.g., FaceNet, ArcFace) is likely to significantly improve accuracy.
- **Classifier choice**: Trying alternative classifiers (k-NN, softmax classifier on embeddings) or tuning SVM hyperparameters (`C`, kernel) could improve results.
- **Single-face assumption**: The pipeline currently only processes the first detected face (`faces[0]`) per image; multi-face images are not fully handled.
- **Local vs. Colab paths**: Model saving/loading currently assumes a Google Drive path; this should be parameterized for portability.

## Acknowledgements

- **LFW Dataset**: Labeled Faces in the Wild, via `scikit-learn`.
- **MTCNN**: Multi-task Cascaded Convolutional Networks for face detection.
- **EfficientNet-Lite0**: Pretrained feature extractor from TensorFlow Hub.
