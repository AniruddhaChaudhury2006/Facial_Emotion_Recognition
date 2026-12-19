# 🎭 Facial Emotion Recognition (FER) with Convolutional Neural Networks

Welcome to the **Facial Emotion Recognition (FER)** project! This repository contains an end-to-end Deep Learning pipeline built using TensorFlow and Keras to classify human facial expressions into seven distinct emotion categories: **Angry, Disgust, Fear, Happy, Neutral, Sad, and Surprise**.

Our architecture is designed to capture local spatial details (like micro-expressions on eyebrows, eyes, and mouth shapes) and process them through deep convolutional blocks to yield highly confident classification results.

---

## 📌 Project Overview

Understanding human emotions from visual cues is a fundamental task in computer vision with vast applications in Human-Computer Interaction (HCI), mental health monitoring, feedback analysis, and smart environments.

This project processes $48 \times 48$ grayscale face images and outputs a probability distribution over the seven emotion classes using a state-of-the-art Deep CNN.

### Key Features
* **Robust Data Pipeline**: Optimized ingestion of custom-zipped structures, using automated file-mapping, shuffling, and feature extraction.
* **Modern Deep CNN Architecture**: Utilizes progressive spatial reduction and capacity scaling (up to 512 channels) with aggressive Dropout regularization to prevent overfitting.
* **Interactive Inference Suite**: Simple interactive utility to test random test-set images, plotting predictions alongside ground truth labels.
 Link:
---

## 📊 Dataset

The model is trained and validated on Facial Expression Dataset (https://www.kaggle.com/datasets/aadityasinghal/facial-expression-dataset).

### Directory Layout
```text
EmotionDataset/
├── train/
│   └── train/
│       ├── angry/      # Subfolders containing classified face images
│       ├── disgust/
│       ├── ...
├── test/
│   └── test/
│       ├── angry/
│       ├── disgust/
│       └── ...
```

### Data Visualization
Below is the distribution of classes across our training dataset:

* **Highly Representative Class**: `Happy` (over 7000 images).
* **Underrepresented/Minor Class**: `Disgust` (under 1000 images).

---

## 🧠 Model Architecture

To balance spatial parameter complexity with model expressiveness, we built a sequentially layered Deep Convolutional Neural Network:

| Layer Type | Filters / Units | Kernel / Pooling Size | Dropout | Activation | Output Shape |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Input** | - | - | - | - | `(48, 48, 1)` |
| **Conv2D** | 128 | $3 \times 3$ | - | ReLU | `(46, 46, 128)` |
| **MaxPooling2D** | - | $2 \times 2$ | - | - | `(23, 23, 128)` |
| **Dropout** | - | - | 40% | - | `(23, 23, 128)` |
| **Conv2D** | 256 | $3 \times 3$ | - | ReLU | `(21, 21, 256)` |
| **MaxPooling2D** | - | $2 \times 2$ | - | - | `(10, 10, 256)` |
| **Dropout** | - | - | 40% | - | `(10, 10, 256)` |
| **Conv2D** | 512 | $3 \times 3$ | - | ReLU | `(8, 8, 512)` |
| **MaxPooling2D** | - | $2 \times 2$ | - | - | `(4, 4, 512)` |
| **Dropout** | - | - | 40% | - | `(4, 4, 512)` |
| **Conv2D** | 512 | $3 \times 3$ | - | ReLU | `(2, 2, 512)` |
| **MaxPooling2D** | - | $2 \times 2$ | - | - | `(1, 1, 512)` |
| **Dropout** | - | - | 40% | - | `(1, 1, 512)` |
| **Flatten** | - | - | - | - | `(512)` |
| **Dense** | 512 | - | - | ReLU | `(512)` |
| **Dropout** | - | - | 40% | - | `(512)` |
| **Dense** | 256 | - | - | ReLU | `(256)` |
| **Dropout** | - | - | 30% | - | `(256)` |
| **Dense (Output)**| 7 | - | - | Softmax | `(7)` |

### Optimization Strategy
* **Optimizer**: Adam ($lr=0.001$ default)
* **Loss Function**: Categorical Crossentropy
* **Evaluation Metric**: Accuracy

---

## 📈 Training Performance

The model was trained for **100 epochs** with a batch size of `128`:

* **Training Accuracy**: ~72.1%
* **Validation Accuracy**: ~63.6%
* **Observations**: The graphs demonstrate steady convergence. The model successfully navigates overfitting constraints through continuous spatial and fully connected Dropout implementations.

---

## 🚀 Getting Started

### 1. Prerequisites
Ensure you have Python 3.10+ installed along with the following libraries:
```bash
pip install numpy pandas tensorflow keras matplotlib seaborn scikit-learn pillow tqdm
```

### 2. Running the Code in Google Colab
1. Upload your dataset file named `EmotionDataset.zip` to Colab's default storage `/content/`.
2. Execute the notebook sequentially to extract data, preprocess features, train the model, and run interactive predictions.

### 3. Usage & Single Image Prediction
To execute model inferences on custom local images:
```python
import numpy as np
from keras.preprocessing.image import load_img

def predict_emotion(image_path, model, label_encoder):
    img = load_img(image_path, color_mode='grayscale', target_size=(48, 48))
    img_array = np.array(img) / 255.0
    img_array = img_array.reshape(1, 48, 48, 1)
    
    predictions = model.predict(img_array)
    predicted_class = label_encoder.inverse_transform([predictions.argmax()])[0]
    return predicted_class
```

---

## 🔮 Future Work & Enhancements
* **Data Augmentation**: Integrating horizontal flips, random rotations, and zoom sequences to help generalize the minor classes.
* **Transfer Learning**: Migrating the backbone to ResNet50 or MobileNetV2 for potentially higher accuracy scores.
* **Real-time Inference**: Deploying via OpenCV webcam captures.

---

## 👨‍💻 Contributing
Contributions are welcome! Please open an issue or submit a pull request if you have ideas on how to improve network accuracy or simplify the data pipeline.
```
