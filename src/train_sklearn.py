import numpy as np
from preprocess import load_fashion_mnist
from model_sklearn import train_baseline

if __name__ == '__main__':
    (x_train, y_train), (x_test, y_test) = load_fashion_mnist()
    model, acc = train_baseline(x_train, y_train, x_test, y_test)
    print(f'Logistic Regression baseline accuracy: {acc:.4f}')
