from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from cnn import SimpleCNN


BASE_PATH = Path(__file__).resolve().parent.parent


def load_csv_data(file_path):
    data = np.loadtxt(file_path, delimiter=',', skiprows=1)
    X = data[:, 1:].reshape(-1, 1, 28, 28) / 255.0
    y = data[:, 0].astype(int)
    return X, y


def one_hot_encode(y, num_classes=10):
    return np.eye(num_classes)[y]


def accuracy(predictions, labels):
    return np.mean(predictions == labels)


def compute_sensitivity_specificity(y_true, y_pred, num_classes=10):
    sensitivity = []
    specificity = []

    for cls in range(num_classes):
        TP = np.sum((y_pred == cls) & (y_true == cls))
        FN = np.sum((y_pred != cls) & (y_true == cls))
        FP = np.sum((y_pred == cls) & (y_true != cls))
        TN = np.sum((y_pred != cls) & (y_true != cls))

        sens = 100 * TP / (TP + FN) if (TP + FN) != 0 else 0
        spec = 100 * TN / (TN + FP) if (TN + FP) != 0 else 0

        sensitivity.append(sens)
        specificity.append(spec)

    return sensitivity, specificity


def show_misclassifications(X_test, y_test, preds, sample_size=10):
    misclassified_idxs = np.where(preds != y_test)[0]
    if len(misclassified_idxs) == 0:
        print("No misclassifications found!")
        return

    sample_idxs = np.random.choice(misclassified_idxs, size=min(sample_size, len(misclassified_idxs)), replace=False)

    plt.figure(figsize=(15, 3))
    for i, idx in enumerate(sample_idxs):
        img = X_test[idx].reshape(28, 28)
        true_label = y_test[idx]
        predicted_label = preds[idx]

        plt.subplot(1, sample_size, i + 1)
        plt.imshow(img, cmap="gray")
        plt.title(f"T:{true_label} P:{predicted_label}")
        plt.axis("off")
    plt.tight_layout()
    plt.show()


def train(model, X_train, y_train, epochs, batch_size):
    num_samples = X_train.shape[0]
    losses = []
    accs = []
    
    for epoch in range(epochs):
        indices = np.arange(num_samples)
        np.random.shuffle(indices)
        X_train = X_train[indices]
        y_train = y_train[indices]

        epoch_loss = 0
        correct = 0

        for i in range(0, num_samples, batch_size):
            X_batch = X_train[i:i+batch_size]
            y_batch = y_train[i:i+batch_size]
            y_onehot = one_hot_encode(y_batch)

            logits, loss = model.train_step(X_batch, y_onehot)
            preds = np.argmax(logits, axis=1)
            correct += np.sum(preds == y_batch)
            epoch_loss += loss

        avg_loss = 100 * epoch_loss / num_samples
        acc = 100 * correct / num_samples
        losses.append(avg_loss)
        accs.append(acc)

        print(f"Epoch {epoch+1}/{epochs} | Loss: {avg_loss:.4f}% | Accuracy: {acc:.4f}%")
    return losses, accs


def main():
    train_csv = BASE_PATH + "data/mnist_train.csv"
    test_csv = BASE_PATH + "data/mnist_test.csv"

    X_train, y_train = load_csv_data(train_csv)
    X_test, y_test = load_csv_data(test_csv)

    model = SimpleCNN()
    losses, accs = train(model, X_train, y_train, epochs=30, batch_size=16)

    preds = model.predict(X_test)
    test_acc = 100 * accuracy(preds, y_test)
    print(f"\nTest Accuracy: {test_acc:.4f}")

    sensitivity, specificity = compute_sensitivity_specificity(y_test, preds)
    print("\nClass-wise Sensitivity and Specificity:")
    for i in range(10):
        print(f"Class {i} | Sensitivity: {sensitivity[i]:.4f} | Specificity: {specificity[i]:.4f}")

    show_misclassifications(X_test, y_test, preds, sample_size=10)


    plt.figure(figsize=(12, 5))

    plt.subplot(1, 2, 1)
    plt.plot(losses, label="Loss (%)", color='red')
    plt.title("Training Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.grid(True)
    plt.legend()

    plt.subplot(1, 2, 2)
    plt.plot(accs, label="Accuracy (%)", color='green')
    plt.title("Training Accuracy")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.grid(True)
    plt.legend()

    plt.tight_layout()
    plt.show()


    classes = list(range(10))
    bar_width = 0.35
    x = np.arange(len(classes))

    plt.figure(figsize=(10, 5))
    plt.bar(x - bar_width/2, sensitivity, bar_width, label='Sensitivity', color='skyblue')
    plt.bar(x + bar_width/2, specificity, bar_width, label='Specificity', color='salmon')
    plt.xlabel('Digit Class')
    plt.ylabel('Score (%)')
    plt.title('Class-wise Sensitivity and Specificity')
    plt.xticks(x, classes)
    plt.ylim(0, 100)
    plt.legend()
    plt.grid(True, axis='y', linestyle='--', alpha=0.7)
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()
