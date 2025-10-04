import argparse, os
import tensorflow as tf

from preprocess import load_fashion_mnist, make_augmenter
from model_tf import build_cnn
from utils.plotting import plot_learning_curves
from utils.io_utils import ensure_dir, timestamp

def main(args):
    (x_train, y_train), (x_test, y_test) = load_fashion_mnist()

    augmenter = make_augmenter() if args.augment else None
    model = build_cnn(dropout=args.dropout)

    logs_dir = os.path.join('results', 'logs', f'run-{timestamp()}')
    ensure_dir(logs_dir)

    callbacks = [
        tf.keras.callbacks.TensorBoard(log_dir=logs_dir),
        tf.keras.callbacks.ModelCheckpoint(
            filepath=os.path.join('saved_models', 'cnn_fashion_mnist.keras'),
            save_best_only=True,
            monitor='val_accuracy',
            mode='max'
        ),
        tf.keras.callbacks.EarlyStopping(patience=3, restore_best_weights=True, monitor='val_accuracy')
    ]

    train_data = x_train
    if augmenter is not None:
        train_data = augmenter(x_train)

    history = model.fit(
        train_data, y_train,
        validation_split=0.1,
        epochs=args.epochs,
        batch_size=args.batch_size,
        callbacks=callbacks,
        shuffle=True,
        verbose=2
    )

    ensure_dir('results')
    plot_learning_curves(history, out_path=os.path.join('results', 'learning_curves.png'))

    test_loss, test_acc = model.evaluate(x_test, y_test, verbose=0)
    print(f"Test accuracy: {test_acc:.4f}")

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--epochs', type=int, default=8)
    parser.add_argument('--batch_size', type=int, default=128)
    parser.add_argument('--augment', type=int, default=1, help='1 to use simple augmentation')
    parser.add_argument('--dropout', type=float, default=0.3)
    args = parser.parse_args()
    main(args)
