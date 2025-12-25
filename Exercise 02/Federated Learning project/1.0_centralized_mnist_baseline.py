import pandas as pd
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import matplotlib.pyplot as plt


# Απλό Dataset για MNIST από CSV
class MNISTCsvDataset(Dataset):
    def __init__(self, csv_file):
        """
        Υποθέτουμε ότι το CSV έχει συνολικά 785 στήλες:
          - Στην 1η στήλη υπάρχει το label
          - Στις επόμενες 784 στήλες, οι τιμές των pixels (28x28)
        """
        # Διαβάζουμε το CSV, παρακάμπτοντας πιθανό header
        data = pd.read_csv(csv_file, header=None, skiprows=1).values

        # Εξάγουμε label και pixels
        self.y = data[:, 0].astype(np.int64)  # label στην 1η στήλη
        self.X = data[:, 1:].astype(np.float32)  # υπόλοιπες 784 στήλες

        # Κάνουμε scale τις τιμές των pixels από 0..255 σε 0..1
        self.X = self.X / 255.0

        # Μέγεθος συνόλου
        self.n_samples = self.X.shape[0]

    def __len__(self):
        return self.n_samples

    def __getitem__(self, idx):
        # Μετατροπή σε σχήμα [1, 28, 28] (ασπρόμαυρη εικόνα)
        image_1d = self.X[idx]
        image_2d = image_1d.reshape(28, 28)
        image_3d = np.expand_dims(image_2d, axis=0)

        label = self.y[idx]

        # Δημιουργία torch.Tensor
        image_tensor = torch.tensor(image_3d, dtype=torch.float32)
        label_tensor = torch.tensor(label, dtype=torch.long)
        return image_tensor, label_tensor


# Απλό CNN (τύπου LeNet) για MNIST
class SimpleCNN(nn.Module):
    def __init__(self, num_classes=10):
        super(SimpleCNN, self).__init__()
        self.conv1 = nn.Conv2d(1, 32, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)
        self.fc1 = nn.Linear(64 * 7 * 7, 128)
        self.fc2 = nn.Linear(128, num_classes)
        self.relu = nn.ReLU()

    def forward(self, x):
        x = self.conv1(x)  # => [B, 32, 28, 28]
        x = self.relu(x)
        x = self.pool(x)  # => [B, 32, 14, 14]
        x = self.conv2(x)  # => [B, 64, 14, 14]
        x = self.relu(x)
        x = self.pool(x)  # => [B, 64, 7, 7]
        x = x.view(x.size(0), -1)
        x = self.fc1(x)
        x = self.relu(x)
        x = self.fc2(x)
        return x


# Συνάρτηση εκπαίδευσης για 1 εποχή
def train_one_epoch(model, dataloader, criterion, optimizer, device):
    model.train()
    running_loss = 0.0
    total = 0
    correct = 0

    for images, labels in dataloader:
        images = images.to(device)
        labels = labels.to(device)

        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        running_loss += loss.item() * images.size(0)
        _, predicted = torch.max(outputs, 1)
        total += labels.size(0)
        correct += (predicted == labels).sum().item()

    epoch_loss = running_loss / total
    epoch_acc = 100.0 * correct / total
    return epoch_loss, epoch_acc


# Συνάρτηση αξιολόγησης σε validation / test set
def evaluate(model, dataloader, criterion, device):
    model.eval()
    running_loss = 0.0
    total = 0
    correct = 0

    with torch.no_grad():
        for images, labels in dataloader:
            images = images.to(device)
            labels = labels.to(device)
            outputs = model(images)
            loss = criterion(outputs, labels)

            running_loss += loss.item() * images.size(0)
            _, predicted = torch.max(outputs, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()

    epoch_loss = running_loss / total
    epoch_acc = 100.0 * correct / total
    return epoch_loss, epoch_acc


# Κύρια ροή εκτέλεσης
if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Using device:", device)

    train_csv = "mnist_train.csv"
    test_csv = "mnist_test.csv"

    train_dataset = MNISTCsvDataset(train_csv)
    test_dataset = MNISTCsvDataset(test_csv)

    # Δοκιμή διαφορετικών batch_size και learning_rate
    batch_sizes = [32, 64]
    learning_rates = [0.01, 0.001]
    num_epochs = 5

    experiment_results = []

    for bsz in batch_sizes:
        for lr in learning_rates:
            print(f"\nΞεκινάει πείραμα με batch_size={bsz} και learning_rate={lr}.")

            train_loader = DataLoader(train_dataset, batch_size=bsz, shuffle=True)
            test_loader = DataLoader(test_dataset, batch_size=bsz, shuffle=False)

            model = SimpleCNN(num_classes=10).to(device)

            criterion = nn.CrossEntropyLoss()
            optimizer = optim.Adam(model.parameters(), lr=lr)

            train_losses = []
            test_losses = []
            test_accuracies = []

            for epoch in range(num_epochs):
                train_loss, train_acc = train_one_epoch(model, train_loader, criterion, optimizer, device)
                test_loss, test_acc = evaluate(model, test_loader, criterion, device)

                train_losses.append(train_loss)
                test_losses.append(test_loss)
                test_accuracies.append(test_acc)

                print(f"Epoch [{epoch + 1}/{num_epochs}], "
                      f"Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.2f}%, "
                      f"Test Loss: {test_loss:.4f}, Test Acc: {test_acc:.2f}%")

            # Αποθήκευση αποτελεσμάτων πειράματος
            experiment_results.append({
                'batch_size': bsz,
                'learning_rate': lr,
                'train_losses': train_losses,
                'test_losses': test_losses,
                'test_accs': test_accuracies
            })

            # Σχεδίαση γραφημάτων για αξιολόγηση
            epochs_range = range(1, num_epochs + 1)
            plt.figure(figsize=(12, 4))

            plt.subplot(1, 2, 1)
            plt.plot(epochs_range, train_losses, label='Train Loss')
            plt.plot(epochs_range, test_losses, label='Test Loss')
            plt.title(f'Καμπύλες Loss (bsz={bsz}, lr={lr})')
            plt.xlabel('Epoch')
            plt.ylabel('Loss')
            plt.legend()

            plt.subplot(1, 2, 2)
            plt.plot(epochs_range, test_accuracies, label='Test Accuracy', color='green')
            plt.title(f'Ακρίβεια (bsz={bsz}, lr={lr})')
            plt.xlabel('Epoch')
            plt.ylabel('Accuracy (%)')
            plt.legend()

            plt.tight_layout()
            plt.show()

    print("\nΌλοκληρωση αποτελεσματων.")
