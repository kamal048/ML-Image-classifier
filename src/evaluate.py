import argparse, os
import numpy as np
import tensorflow as tf

from preprocess import load_fashion_mnist
from utils.plotting import plot_confusion

CLASS_NAMES = [
    'T-shirt/top', 'Trouser', 'Pullover', 'Dress', 'Coat',
    'Sandal', 'Shirt', 'Sneaker', 'Bag', 'Ankle boot'
]

def main(args):
    (_, _), (x_test, y_test) = load_fashion_mnist()
    model = tf.keras.models.load_model(args.model_path)
    probs = model.predict(x_test, verbose=0)
    preds = probs.argmax(axis=1)
    acc = (preds == y_test).mean()
    print(f'Test accuracy (loaded model): {acc:.4f}')

    os.makedirs('results', exist_ok=True)
    plot_confusion(y_test, preds, out_path=os.path.join('results', 'confusion_matrix.png'), class_names=CLASS_NAMES)
    print('Saved confusion matrix to results/confusion_matrix.png')

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--model_path', type=str, default='saved_models/cnn_fashion_mnist.keras')
    args = parser.parse_args()
    main(args)
