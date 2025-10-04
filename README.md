# ML Image Classifier (TensorFlow + Scikit-learn)

A clean, resume-ready image classification project that uses **TensorFlow/Keras** for a CNN model and **Scikit-learn** for a classic baseline. It targets Fashion-MNIST by default (10 classes, 28x28 grayscale).

## Features
- TensorFlow/Keras CNN achieving ~88–92% test accuracy on Fashion-MNIST (varies by epochs/hyperparams)
- Scikit-learn baseline (Logistic Regression) for comparison
- Organized repo with `src/` pipeline modules
- Confusion matrix + learning curve plots saved to `results/`
- TensorBoard logs enabled for the TF model
- Saved models in `saved_models/`

## Project Structure
```
ml-image-classifier/
├─ data/                 # (optional) dataset utilities
├─ notebooks/            # space for explorations
├─ results/              # plots & metrics
├─ saved_models/         # saved models
├─ src/
│  ├─ preprocess.py
│  ├─ model_tf.py
│  ├─ model_sklearn.py
│  ├─ train_tf.py
│  ├─ train_sklearn.py
│  ├─ evaluate.py
│  └─ utils/
│     ├─ plotting.py
│     └─ io_utils.py
├─ requirements.txt
└─ README.md
```

## Quickstart

### 1) Create & activate a virtual environment (recommended)
```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux:
source .venv/bin/activate
```

### 2) Install dependencies
```bash
pip install -r requirements.txt
```

### 3) Train the TensorFlow CNN
```bash
python src/train_tf.py --epochs 8 --batch_size 128 --augment 1
```
This will:
- Download Fashion-MNIST automatically via Keras
- Train a small CNN with optional augmentation
- Log TensorBoard summaries to `results/logs`
- Save the model to `saved_models/cnn_fashion_mnist.keras`
- Save training curves to `results/learning_curves.png`

**View TensorBoard:**
```bash
tensorboard --logdir results/logs --port 6006
```

### 4) Train the Scikit-learn baseline
```bash
python src/train_sklearn.py
```
This trains a Logistic Regression baseline on flattened pixels and prints test accuracy.

### 5) Evaluate saved TF model & plot confusion matrix
```bash
python src/evaluate.py --model_path saved_models/cnn_fashion_mnist.keras
```
Outputs overall accuracy and saves `results/confusion_matrix.png`.

## Results (My Runs)

I trained the models on the **Fashion-MNIST** dataset (60,000 train, 10,000 test images).

- **TensorFlow CNN (8 epochs, batch size 128, with augmentation, dropout=0.3):**  
  **Test accuracy = 0.8495 (~85%)**

- **Scikit-learn Logistic Regression (baseline):**  
  **Test accuracy = 0.8346 (~83%)**

### Artifacts
- 📊 Training curves:  
  `results/learning_curves_acc.png`  
  `results/learning_curves_loss.png`

- 🔢 Confusion matrix:  
  `results/confusion_matrix.png`

- 💾 Saved TensorFlow model:  
  `saved_models/cnn_fashion_mnist.keras`

- 📓 TensorBoard logs:  
  `results/logs/` (view with `tensorboard --logdir results/logs`)

### Notes
- The CNN outperforms the baseline Logistic Regression, showing the value of convolutional layers for capturing spatial patterns in images.  
- With more epochs and tuning (e.g., batch size, dropout), the CNN typically reaches **~88–90%** accuracy.  


