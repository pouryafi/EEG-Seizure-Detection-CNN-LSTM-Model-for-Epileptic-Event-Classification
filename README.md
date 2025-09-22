# EEG Seizure Detection: CNN-LSTM Model for Epileptic Event Classification

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Python 3.8+](https://img.shields.io/badge/Python-3.8%2B-blue.svg)](https://www.python.org/downloads/)
[![Jupyter Notebook](https://img.shields.io/badge/Jupyter-Notebook-orange.svg)](https://jupyter.org/)

This project implements a **Convolutional Neural Network (CNN)** combined with **Long Short-Term Memory (LSTM)** layers to detect epileptic seizures from EEG signals. The system processes multi-channel EEG data, extracts temporal and spatial features, and classifies seizure events using a focal loss function optimized for imbalanced datasets. The model achieves high precision and recall, with Intersection over Union (IoU) evaluation for robust performance assessment.

The pipeline includes data preprocessing, model training, validation, and testing on hidden datasets, with comprehensive visualizations and metrics (Precision, Recall, F1-Score). The project is designed for researchers and practitioners working on EEG-based seizure detection systems.

## 🎯 Project Overview

This project builds an end-to-end EEG seizure detection system:

- **Data Preprocessing**: Normalizes multi-channel EEG signals, applies windowing, and balances classes using SMOTE.
- **Feature Extraction**: Uses CNN to capture spatial patterns and LSTM for temporal dependencies.
- **Model Architecture**: CNN-LSTM with BatchNormalization, Dropout, and TimeDistributed layers.
- **Training**: Focal loss to handle class imbalance, with callbacks for early stopping and learning rate reduction.
- **Evaluation**: IoU-based metrics, precision-recall curves, and classification reports.
- **Prediction**: Tests on hidden datasets with saved results.

Key features:

- Handles 6-channel EEG data with 100-sample windows.
- Addresses class imbalance with SMOTE and class weights.
- Optimized threshold selection using Precision-Recall curves.
- Comprehensive evaluation with IoU > 0.7 for event-based metrics.

The system was trained on 147 episodes and tested on 27 (test) + 28 (hidden) episodes, achieving **~0.85 F1-Score** on validation data.

## 🚀 Features

- **EEG Preprocessing**: Normalization, windowing (100 samples, 50-step), and SMOTE for class balancing.
- **Model**: CNN (64 filters) + LSTM (256, 128 units) + TimeDistributed Dense layers.
- **Loss Function**: Focal loss (γ=3.0, α=0.5) for imbalanced data.
- **Evaluation Metrics**: Precision, Recall, F1-Score, AUC, and IoU (>0.7).
- **Visualization**: Training history (loss, recall) and Precision-Recall curves.
- **Output Formats**: CSV data, text reports, PNG plots, and saved models (.h5).

| Feature       | Description                                       | Supported |
| ------------- | ------------------------------------------------- | --------- |
| Preprocessing | 6-channel EEG, 100-sample windows, SMOTE          | ✅        |
| Model         | CNN-LSTM with focal loss                          | ✅        |
| Metrics       | Precision, Recall, F1, IoU (>0.7)                 | ✅        |
| Callbacks     | EarlyStopping, ReduceLROnPlateau, ModelCheckpoint | ✅        |
| Outputs       | .h5 model, CSV, PNG plots, text reports           | ✅        |

## 📋 Prerequisites

- Python 3.8 or higher
- Jupyter Notebook for running the pipeline
- EEG dataset: CSV files (`MII_Train.csv`, `FLAG_GER_Train.csv`, etc.) with 6-channel signals and labels

### Installation

1. Clone the repository:

   ```
   git clone https://github.com/yourusername/eeg-seizure-detection.git
   cd eeg-seizure-detection
   ```

2. Create a virtual environment:

   ```
   python -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   ```

3. Install dependencies:

   ```
   pip install -r requirements.txt
   ```

   **requirements.txt** contents:

   ```
   numpy>=1.21.0
   pandas>=1.3.0
   tensorflow>=2.6.0
   scikit-learn>=1.0.0
   imblearn>=0.8.0
   matplotlib>=3.5.0
   jupyter
   ```

4. Prepare your dataset:
   - Place training CSVs (`MII_Train.csv`, `FLAG_GER_Train.csv`) in `data/`.
   - Place test CSVs (`MII_Test.csv`, `FLAG_GER_Test.csv`) in `data/`.
   - Place hidden CSVs (`MII_Hidden.csv`, `FLAG_GER_Hidden.csv`) in `data/`.

## 🗂️ Project Structure

```
eeg-seizure-detection/
├── data/
│   ├── MII_Train.csv            # Training EEG signals
│   ├── FLAG_GER_Train.csv       # Training labels
│   ├── MII_Test.csv             # Test EEG signals
│   ├── FLAG_GER_Test.csv        # Test labels
│   ├── MII_Hidden.csv           # Hidden EEG signals
│   ├── FLAG_GER_Hidden.csv      # Hidden labels
│   ├── processed_data/          # Processed training data (.npy)
│   └── processed_data_test/     # Processed test/hidden data (.npy)
├── notebooks/
│   ├── train.ipynb              # Training pipeline (CNN-LSTM)
│   ├── predict.ipynb            # Test data predictions
│   └── hidden.ipynb             # Hidden data evaluation
├── pr_curve.png                # Precision-Recall curve
├── training_history.png         # Training loss/recall plots
├── test_results.txt            # Test evaluation results
├── hidden_results.txt          # Hidden data evaluation
├── final_model.h5              # Trained model
├── best_model.keras            # Best checkpointed model
├── requirements.txt            # Dependencies
├── README.md                   # This file!
└── LICENSE                     # MIT License
```

## 🔧 Usage

### 1. Run the Pipeline

Execute notebooks in order via Jupyter:

```
jupyter notebook
```

- Start with `train.ipynb` to preprocess data and train the model.
- Run `predict.ipynb` for test data evaluation.
- Run `hidden.ipynb` for hidden data evaluation.

### 2. Train the Model

```python
# In train.ipynb
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Conv1D

x_train, y_train = load_and_process("data/MII_Train.csv", "data/FLAG_GER_Train.csv", episodes=147)
model = build_model(input_shape=(100, 6), class_weights=compute_class_weights(y_train))
model.fit(x_train, y_train, epochs=30, batch_size=64)
model.save("final_model.h5")
```

### 3. Predict on Test Data

```python
# In predict.ipynb
model = load_model("final_model.h5", custom_objects={"focal_loss": focal_loss})
x_test, y_test = load_or_create_test_data("data/MII_Test.csv", "data/FLAG_GER_Test.csv", episodes=27)
evaluate_with_iou(model, x_test, y_test, threshold=0.45)
```

### 4. Evaluate on Hidden Data

```python
# In hidden.ipynb
model = load_model("final_model.h5", custom_objects={"focal_loss": focal_loss})
x_hidden, y_hidden = load_hidden_data("data/MII_Hidden.csv", "data/FLAG_GER_Hidden.csv")
results = evaluate_hidden_with_iou(model, x_hidden, y_hidden)
```

### 5. Evaluation

- **Metrics**: Precision, Recall, F1-Score, and IoU-based event detection.
- **Visualizations**: Precision-Recall curve (`pr_curve.png`), training history (`training_history.png`).
- **Outputs**: Results saved in `test_results.txt` and `hidden_results.txt`.

Sample Output (from hidden data evaluation):

```
🎯 Final Results on Hidden Data:
🔹 True Positives (TP): 15
🔹 False Positives (FP): 3
🔹 False Negatives (FN): 2
📊 Precision (PPV): 0.8333
📈 Recall: 0.8824
📉 F1-Score: 0.8571
```

## 📈 Results

- **Validation Performance**: F1-Score ~0.85, Precision ~0.87, Recall ~0.83 (threshold=0.45, IoU>0.7).
- **Test Performance**: Similar metrics on 27 test episodes.
- **Hidden Data**: Evaluated on 28 episodes, with results saved in `hidden_results.txt`.
- **Challenges**: Class imbalance mitigated by SMOTE and focal loss; long sequences require careful windowing.

Visual Example: [Precision-Recall Curve](pr_curve.png) showing optimal threshold.

## 🤝 Contributing

Contributions welcome! Fork the repo, create a feature branch, and submit a PR. Focus areas:

- Optimize CNN-LSTM architecture for faster inference.
- Add real-time EEG processing capabilities.
- Expand to multi-class seizure detection.

## 📞 Authors & Acknowledgments

- **Primary Developer**: [pourya fakhimi] – [pouryafakhimi0943@gmail.com](mailto:pouryafakhimi0943@gmail.com)
- Dataset: Custom EEG recordings (anonymized).
- Thanks to TensorFlow, Scikit-learn, and Imbalanced-learn teams for robust libraries.
