<!-- ====================================================== -->
<!-- DEEP LEARNING MODEL - FACIAL EMOTION CLASSIFICATION    -->
<!-- ====================================================== -->

<p align="center">
  <img src="https://capsule-render.vercel.app/api?type=waving&color=0:141E30,50:243B55,100:0072FF&height=250&section=header&text=DEEP%20LEARNING%20MODEL&fontSize=42&fontColor=ffffff&animation=fadeIn&fontAlignY=35&desc=FACIAL%20EMOTION%20CLASSIFICATION&descAlignY=58&descSize=19" width="100%">
</p>

<h1 align="center">🧠 Deep Learning Model for<br>Facial Emotion Classification</h1>

<h3 align="center">
CNN • VGG16 • ResNet50V2<br>
Computer Vision | Transfer Learning | Artificial Intelligence
</h3>

<p align="center">
  <img src="https://img.shields.io/badge/Project-Deep%20Learning-0072FF?style=for-the-badge">
  <img src="https://img.shields.io/badge/Domain-Computer%20Vision-8A2BE2?style=for-the-badge">
  <img src="https://img.shields.io/badge/Task-Image%20Classification-009688?style=for-the-badge">
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3776AB?style=flat-square&logo=python&logoColor=white">
  <img src="https://img.shields.io/badge/TensorFlow-FF6F00?style=flat-square&logo=tensorflow&logoColor=white">
  <img src="https://img.shields.io/badge/Keras-D00000?style=flat-square&logo=keras&logoColor=white">
  <img src="https://img.shields.io/badge/OpenCV-5C3EE8?style=flat-square&logo=opencv&logoColor=white">
  <img src="https://img.shields.io/badge/NumPy-013243?style=flat-square&logo=numpy&logoColor=white">
  <img src="https://img.shields.io/badge/Gradio-F97316?style=flat-square">
</p>

<p align="center">
  <a href="https://github.com/shahidazam2020-oss/Deep-Learning-Model-for-Facial-Emotion-Classification">
    <img src="https://img.shields.io/github/stars/shahidazam2020-oss/Deep-Learning-Model-for-Facial-Emotion-Classification?style=social">
  </a>
  <a href="https://github.com/shahidazam2020-oss/Deep-Learning-Model-for-Facial-Emotion-Classification/fork">
    <img src="https://img.shields.io/github/forks/shahidazam2020-oss/Deep-Learning-Model-for-Facial-Emotion-Classification?style=social">
  </a>
  <img src="https://img.shields.io/github/last-commit/shahidazam2020-oss/Deep-Learning-Model-for-Facial-Emotion-Classification?style=flat-square">
  <img src="https://img.shields.io/github/repo-size/shahidazam2020-oss/Deep-Learning-Model-for-Facial-Emotion-Classification?style=flat-square">
</p>

<p align="center">
  <a href="#-overview">Overview</a> •
  <a href="#-features">Features</a> •
  <a href="#-architecture">Architecture</a> •
  <a href="#-models">Models</a> •
  <a href="#-results">Results</a> •
  <a href="#-installation">Installation</a> •
  <a href="#-contact">Contact</a>
</p>

---

# 📑 Table of Contents

- [Overview](#-overview)
- [Features](#-features)
- [Project Objectives](#-project-objectives)
- [Emotion Categories](#-emotion-categories)
- [System Architecture](#-system-architecture)
- [Deep Learning Models](#-deep-learning-models)
- [Dataset](#-dataset)
- [Data Preprocessing](#-data-preprocessing)
- [Data Augmentation](#-data-augmentation)
- [Training Strategy](#-training-strategy)
- [Model Evaluation](#-model-evaluation)
- [Results](#-results)
- [Prediction Interface](#-prediction-interface)
- [Technology Stack](#-technology-stack)
- [Repository Structure](#-repository-structure)
- [Installation](#-installation)
- [Execution](#-execution)
- [Limitations](#-limitations)
- [Future Improvements](#-future-improvements)
- [Contributions](#-contributions)
- [License](#-license)
- [Contact](#-contact)

---

# 🌟 Overview

Facial Emotion Classification is a deep learning and computer vision project designed to identify human facial expressions from digital images.

This project investigates three different deep learning architectures:

1. Custom Convolutional Neural Network (CNN)
2. VGG16 Transfer Learning
3. ResNet50V2 Transfer Learning

The system follows a complete image classification workflow, including image preprocessing, data augmentation, class imbalance handling, model training, performance evaluation, and emotion prediction.

The objective is to explore how different deep learning architectures perform when classifying facial expressions into seven emotion categories.

---

# ✨ Features

| Feature | Description |
|---|---|
| 🧠 Custom CNN | Custom convolutional neural network |
| 🚀 VGG16 | ImageNet-based transfer learning |
| ⚡ ResNet50V2 | Residual network architecture |
| 🖼️ Image Processing | Image resizing and normalization |
| 🔄 Data Augmentation | Improves training data diversity |
| ⚖️ Class Weighting | Handles class imbalance |
| 🎯 Fine-Tuning | Optimizes pretrained models |
| 🛡️ Early Stopping | Helps control overfitting |
| 💾 Model Saving | Saves trained models |
| 📊 Confusion Matrix | Analyzes classification errors |
| 📈 ROC Analysis | Evaluates class-wise performance |
| 🌐 Gradio | Interactive image prediction |

---

# 🎯 Project Objectives

- Develop a deep learning model for facial emotion classification.
- Explore different CNN architectures.
- Compare custom CNN with pretrained models.
- Apply transfer learning techniques.
- Improve image representation through preprocessing.
- Address class imbalance using class weights.
- Evaluate model performance using multiple metrics.
- Analyze classification errors.
- Develop an interactive emotion prediction workflow.

---

# 😊 Emotion Categories

The classification system recognizes seven facial emotion categories.

| Label | Emotion | Expression |
|---|---|---|
| 0 | 😠 Angry | Anger |
| 1 | 🤢 Disgust | Disgust |
| 2 | 😨 Fear | Fear |
| 3 | 😄 Happy | Happiness |
| 4 | 😐 Neutral | Neutrality |
| 5 | 😢 Sad | Sadness |
| 6 | 😲 Surprise | Surprise |

---

# 🏗️ System Architecture

The complete project workflow is illustrated below.

```mermaid
flowchart TD
    A["📁 Facial Image Dataset"] --> B["🧹 Image Preprocessing"]
    B --> C["🔄 Data Augmentation"]
    C --> D["⚖️ Class Weight Calculation"]
    D --> E["🧠 Deep Learning Models"]

    E --> F["Custom CNN"]
    E --> G["VGG16"]
    E --> H["ResNet50V2"]

    F --> I["⚙️ Model Training"]
    G --> I
    H --> I

    I --> J["📊 Model Evaluation"]
    J --> K["📈 Performance Analysis"]
    K --> L["💾 Model Saving"]
    L --> M["🌐 Gradio Interface"]
    M --> N["😊 Emotion Prediction"]

    style A fill:#243B55,color:#fff
    style E fill:#0072FF,color:#fff
    style J fill:#8A2BE2,color:#fff
    style N fill:#009688,color:#fff
```

---

# 🧠 Deep Learning Models

## 1. Custom Convolutional Neural Network (CNN)

The first approach implements a custom CNN architecture to extract facial features directly from image data.

### Configuration

| Parameter | Configuration |
|---|---|
| Input Resolution | 48 × 48 |
| Input Channels | 1 |
| Architecture | Custom CNN |
| Activation | ReLU |
| Output Activation | Softmax |
| Classes | 7 |

### CNN Architecture

```mermaid
flowchart TD
    A["Input Image 48×48×1"]
    B["Convolutional Layer"]
    C["Batch Normalization"]
    D["ReLU Activation"]
    E["Max Pooling"]
    F["Dropout"]
    G["Additional Convolutional Layers"]
    H["Flatten"]
    I["Fully Connected Layers"]
    J["Softmax - 7 Classes"]

    A --> B --> C --> D --> E --> F
    F --> G --> H --> I --> J
```

### Main Components

- Convolutional layers
- ReLU activation
- Batch normalization
- Max pooling
- Dropout
- L2 regularization
- Fully connected layers
- Softmax classification

## 2. VGG16 Transfer Learning

VGG16 is a pretrained convolutional neural network that uses ImageNet weights to extract meaningful visual features.

The pretrained convolutional base is combined with additional classification layers for facial emotion recognition.

### Configuration

| Parameter | Configuration |
|---|---|
| Architecture | VGG16 |
| Pretrained Weights | ImageNet |
| Input Resolution | 224 × 224 |
| Input Channels | 3 |
| Learning Approach | Transfer Learning |
| Optimizer | Adam |
| Loss | Categorical Cross-Entropy |
| Classes | 7 |

### VGG16 Architecture

```mermaid
flowchart TD
    A["Input Image 224×224×3"]
    B["Pretrained VGG16"]
    C["Feature Extraction"]
    D["Flatten"]
    E["Dense 1024 + ReLU"]
    F["Dropout"]
    G["Dense 512 + ReLU"]
    H["Dropout"]
    I["Dense 7 + Softmax"]
    A --> B --> C --> D --> E --> F --> G --> H --> I
```

### Techniques

- ImageNet pretrained weights
- Transfer learning
- Fine-tuning
- Adam optimizer
- Categorical cross-entropy
- Dropout regularization

## 3. ResNet50V2 Transfer Learning

ResNet50V2 is a deep residual network that uses skip connections to support effective feature learning.

The pretrained architecture is adapted for seven-class facial emotion classification.

### Configuration

| Parameter | Configuration |
|---|---|
| Architecture | ResNet50V2 |
| Pretrained Weights | ImageNet |
| Input Resolution | 224 × 224 |
| Input Channels | 3 |
| Learning Approach | Transfer Learning |
| Optimizer | Adam |
| Output Activation | Softmax |
| Classes | 7 |

### ResNet50V2 Architecture

```mermaid
flowchart TD
    A["Input Image 224×224×3"]
    B["Pretrained ResNet50V2"]
    C["Feature Extraction"]
    D["Dropout"]
    E["Batch Normalization"]
    F["Flatten"]
    G["Dense Layer + ReLU"]
    H["Dropout"]
    I["Dense 7 + Softmax"]
    J["Emotion Prediction"]

    A --> B --> C --> D --> E --> F --> G --> H --> I --> J
```

---

# 📊 Dataset

The project uses facial emotion images organized into training and testing directories.

### Dataset Organization

```text
Dataset/
│
├── train/
│   ├── angry/
│   ├── disgust/
│   ├── fear/
│   ├── happy/
│   ├── neutral/
│   ├── sad/
│   └── surprise/
│
└── test/
    ├── angry/
    ├── disgust/
    ├── fear/
    ├── happy/
    ├── neutral/
    ├── sad/
    └── surprise/
```

### Dataset Information

| Property | Description |
|---|---|
| Data Type | Facial Images |
| Training Directory | `train/` |
| Testing Directory | `test/` |
| Classification | Multi-Class |
| Number of Classes | 7 |
| Loading Method | Keras ImageDataGenerator |
| Organization | Class-Based Folders |

---

# 🧹 Data Preprocessing

Image preprocessing prepares facial images for deep learning architectures.

### Image Dimensions

| Model | Resolution | Channels |
|---|---|---|
| Custom CNN | 48 × 48 | 1 |
| VGG16 | 224 × 224 | 3 |
| ResNet50V2 | 224 × 224 | 3 |

### Normalization

Pixel values are normalized from the original range:

`0–255`

To:

`0–1`

This helps standardize image inputs during model training.

---

# 🔄 Data Augmentation

Data augmentation introduces variations into training images.

| Transformation | Configuration |
|---|---|
| Rotation | ±10° |
| Zoom | 0.2 |
| Width Shift | 0.1 |
| Height Shift | 0.1 |
| Horizontal Flip | Enabled |
| Fill Mode | Nearest |

### Benefits

- Increases training diversity.
- Helps reduce overfitting.
- Improves image variation.
- Supports model generalization.

---

# ⚖️ Class Imbalance Handling

Class weighting is used to address differences in the number of training samples across emotion categories.

The project uses the `compute_class_weight` function from Scikit-learn.

```python
from sklearn.utils.class_weight import compute_class_weight

class_weights = compute_class_weight(
    class_weight="balanced",
    classes=classes,
    y=train_generator.classes
)

class_weights_dict = dict(enumerate(class_weights))
```

---

# ⚙️ Training Strategy

| Technique | Purpose |
|---|---|
| Image Augmentation | Increase data diversity |
| Class Weighting | Address class imbalance |
| Transfer Learning | Utilize pretrained features |
| Fine-Tuning | Adapt pretrained architectures |
| Dropout | Reduce overfitting |
| Batch Normalization | Normalize activations |
| L2 Regularization | Control model complexity |
| Early Stopping | Stop when improvement stalls |
| Learning Rate Reduction | Optimize learning rate |
| Model Checkpointing | Save selected models |
| CSV Logging | Record training history |

---

# 📊 Model Evaluation

The project evaluates classification performance using multiple metrics.

| Metric | Purpose |
|---|---|
| Accuracy | Overall classification correctness |
| Precision | Correctness of positive predictions |
| Recall | Identification of actual class instances |
| F1-Score | Balance between precision and recall |
| Confusion Matrix | Class-wise prediction analysis |
| ROC Curve | Classification discrimination |
| AUC | Area under the ROC curve |

### Evaluation Workflow

```mermaid
flowchart TD
    A["🧠 Trained Model"]
    B["📁 Testing Dataset"]
    C["🎯 Model Predictions"]
    D["Accuracy"]
    E["Precision / Recall / F1"]
    F["Confusion Matrix"]
    G["ROC Curves and AUC"]
    H["📊 Performance Analysis"]

    A --> B --> C
    C --> D
    C --> E
    C --> F
    C --> G
    D --> H
    E --> H
    F --> H
    G --> H
```

---

# 📈 Results

The following sections can display the actual outputs generated by your executed notebook.

### 1. Model Accuracy

<!-- Add your actual accuracy graph here -->

```text
assets/accuracy_comparison.png
```

### 2. Training and Validation Loss

<!-- Add your actual loss graph here -->

```text
assets/loss_comparison.png
```

### 3. Confusion Matrix

<!-- Add your actual confusion matrix here -->

```text
assets/confusion_matrix.png
```

### 4. ROC Curve

<!-- Add your actual ROC curve here -->

```text
assets/roc_curve.png
```

### 5. Classification Report

| Metric | Value |
|---|---|
| Accuracy | To be generated |
| Precision | To be generated |
| Recall | To be generated |
| F1-Score | To be generated |
| AUC | To be generated |

**Note:** Actual numerical results should be inserted after running the notebook. No experimental performance values are assumed or fabricated.

---

# 🌐 Prediction Interface

The project includes an interactive image prediction workflow using Gradio.

### Prediction Pipeline

```mermaid
flowchart TD
    A["📷 Upload Facial Image"]
    B["🧹 Image Preprocessing"]
    C["📐 Resize Image"]
    D["🔢 Normalization"]
    E["🧠 Trained Model"]
    F["📊 Emotion Probabilities"]
    G["🎯 Highest Probability"]
    H["😊 Predicted Emotion"]

    A --> B --> C --> D --> E --> F --> G --> H
```

### Prediction Process

1. Upload a facial image.
2. Preprocess the image.
3. Resize it according to the selected model.
4. Normalize pixel values.
5. Pass the image to the trained model.
6. Generate emotion probabilities.
7. Display the predicted emotion.

---

# 🛠️ Technology Stack

| Category | Technologies |
|---|---|
| Programming Language | Python |
| Deep Learning | TensorFlow, Keras |
| Computer Vision | OpenCV |
| Numerical Computing | NumPy |
| Data Processing | Pandas |
| Visualization | Matplotlib, Seaborn |
| Machine Learning | Scikit-learn |
| Interface | Gradio |
| Development | Jupyter Notebook, Google Colab |

---

# 📁 Repository Structure

```text
Deep-Learning-Model-for-Facial-Emotion-Classification/
│
├── train/
│
├── test/
│
├── Deep Learning Model for Facial Emotion Classification.ipynb
│
├── README.md
│
└── assets/
    ├── accuracy_comparison.png
    ├── loss_comparison.png
    ├── confusion_matrix.png
    └── roc_curve.png
```

The `assets/` images are optional result files to add after generating your evaluation plots.

---

# 💻 Installation

Clone the repository:

```bash
git clone https://github.com/shahidazam2020-oss/Deep-Learning-Model-for-Facial-Emotion-Classification.git
```

Navigate to the project directory:

```bash
cd Deep-Learning-Model-for-Facial-Emotion-Classification
```

Install the required libraries:

```bash
pip install tensorflow numpy pandas matplotlib seaborn scikit-learn opencv-python gradio
```

---

# 🚀 Execution

Open the notebook:

```text
Deep Learning Model for Facial Emotion Classification.ipynb
```

You can execute it using:

- Jupyter Notebook
- JupyterLab
- Google Colab
- Visual Studio Code

Run the notebook cells in sequence to perform preprocessing, model training, evaluation, and prediction.

---

# 🔬 Experimental Workflow

The experimental workflow follows these stages:

1. Dataset preparation.
2. Image preprocessing.
3. Data augmentation.
4. Class imbalance handling.
5. CNN model development.
6. VGG16 transfer learning.
7. ResNet50V2 transfer learning.
8. Model training and fine-tuning.
9. Performance evaluation.
10. Model comparison.
11. Interactive prediction.

---

# ⚠️ Limitations

- Model performance depends on dataset quality.
- Facial expressions may vary across individuals.
- Lighting and image quality can affect predictions.
- Class imbalance may influence classification performance.
- Predictions should not be considered definitive interpretations of human emotions.

---

# 🚀 Future Improvements

- Explore Vision Transformers.
- Investigate EfficientNet architectures.
- Improve model generalization.
- Expand the dataset.
- Optimize model inference speed.
- Develop real-time webcam-based emotion classification.
- Explore explainable AI techniques.
- Improve deployment capabilities.

---

# 📚 Learning Outcomes

This project provides practical experience in:

- Deep learning model development.
- CNN architecture design.
- Transfer learning.
- Image preprocessing.
- Data augmentation.
- Model optimization.
- Multi-class classification.
- Performance evaluation.
- Computer vision applications.

---

# 🤝 Contributions

Contributions, suggestions, and improvements are welcome.

1. Fork the repository.
2. Create a new branch.
3. Implement your changes.
4. Submit a pull request.

---

# 📜 License

This repository is available for educational and research purposes. Please check the repository for licensing information.

---

# 👨‍💻 About the Author

**Shahid Azam**

Computer Science | Artificial Intelligence | Machine Learning | Deep Learning | Computer Vision

Interested in developing practical AI solutions and exploring intelligent systems through research and experimentation.

---

# 🔗 Contact

<p align="center">
  <a href="https://github.com/shahidazam2020-oss">
    <img src="https://img.shields.io/badge/GitHub-181717?style=for-the-badge&logo=github&logoColor=white">
  </a>
  <a href="https://www.linkedin.com/in/shahid-azam-mughal-787b58235">
    <img src="https://img.shields.io/badge/LinkedIn-0A66C2?style=for-the-badge&logo=linkedin&logoColor=white">
  </a>
  <a href="https://orcid.org/0009-0001-6825-8863">
    <img src="https://img.shields.io/badge/ORCID-A6CE39?style=for-the-badge&logo=orcid&logoColor=white">
  </a>
  <a href="https://www.researchgate.net/profile/Shahid-Azam-5">
    <img src="https://img.shields.io/badge/ResearchGate-00CCBB?style=for-the-badge&logo=researchgate&logoColor=white">
  </a>
</p>

<p align="center">
  ⭐ If you find this project useful, consider giving it a star!
</p>

<p align="center">
  <b>Thank you for visiting my repository!</b>
</p>
