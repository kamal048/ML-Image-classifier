import argparse, numpy as np, tensorflow as tf
from PIL import Image

CLASS_NAMES = [
    'T-shirt/top', 'Trouser', 'Pullover', 'Dress', 'Coat',
    'Sandal', 'Shirt', 'Sneaker', 'Bag', 'Ankle boot'
]

def load_image(path):
    img = Image.open(path).convert("L")  # grayscale
    img = img.resize((28, 28))
    arr = np.array(img).astype("float32") / 255.0
    arr = arr[..., np.newaxis]           # (28,28,1)
    return np.expand_dims(arr, axis=0)   # (1,28,28,1)

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model_path", default="saved_models/cnn_fashion_mnist.keras")
    p.add_argument("--image", required=True, help="Path to an image file")
    args = p.parse_args()

    model = tf.keras.models.load_model(args.model_path)
    x = load_image(args.image)
    probs = model.predict(x, verbose=0)[0]
    idx = int(np.argmax(probs))
    print(f"Predicted: {CLASS_NAMES[idx]}  (confidence={probs[idx]:.3f})")

if __name__ == "__main__":
    main()
