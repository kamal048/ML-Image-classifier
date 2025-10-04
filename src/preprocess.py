from typing import Tuple
import tensorflow as tf

def load_fashion_mnist() -> Tuple[tuple, tuple]:
    (x_train, y_train), (x_test, y_test) = tf.keras.datasets.fashion_mnist.load_data()
    # Normalize to [0,1]
    x_train = x_train.astype('float32') / 255.0
    x_test  = x_test.astype('float32') / 255.0
    # Add channel dimension
    x_train = x_train[..., tf.newaxis]
    x_test  = x_test[..., tf.newaxis]
    return (x_train, y_train), (x_test, y_test)

def make_augmenter() -> tf.keras.Sequential:
    return tf.keras.Sequential([
        tf.keras.layers.RandomFlip('horizontal'),
        tf.keras.layers.RandomRotation(0.05),
        tf.keras.layers.RandomZoom(0.1, 0.1),
    ], name="augmenter")
