import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay

def plot_learning_curves(history, out_path: str):
    # history: Keras History
    acc = history.history.get('accuracy', [])
    val_acc = history.history.get('val_accuracy', [])
    loss = history.history.get('loss', [])
    val_loss = history.history.get('val_loss', [])

    # Accuracy plot
    plt.figure()
    plt.plot(range(1, len(acc)+1), acc, label='Train Acc')
    if val_acc:
        plt.plot(range(1, len(val_acc)+1), val_acc, label='Val Acc')
    plt.xlabel('Epoch')
    plt.ylabel('Accuracy')
    plt.legend()
    plt.title('Accuracy vs Epochs')
    plt.savefig(out_path.replace('.png', '_acc.png'), bbox_inches='tight')
    plt.close()

    # Loss plot
    plt.figure()
    plt.plot(range(1, len(loss)+1), loss, label='Train Loss')
    if val_loss:
        plt.plot(range(1, len(val_loss)+1), val_loss, label='Val Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.legend()
    plt.title('Loss vs Epochs')
    plt.savefig(out_path.replace('.png', '_loss.png'), bbox_inches='tight')
    plt.close()

def plot_confusion(y_true, y_pred, out_path: str, class_names=None):
    cm = confusion_matrix(y_true, y_pred)
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=class_names)
    plt.figure()
    disp.plot(xticks_rotation=45, values_format='d', cmap=None)  # default colors
    plt.title('Confusion Matrix')
    plt.savefig(out_path, bbox_inches='tight')
    plt.close()
