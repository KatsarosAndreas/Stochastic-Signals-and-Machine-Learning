import os
import pandas as pd
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, TensorDataset
import matplotlib.pyplot as plt
import random

# ------------------------------------------------------
# 1. Διαχωρισμός Δεδομένων (non-IID) σε 10 χρήστες
#    Κάθε χρήστης έχει αποκλειστικά 2 κλάσεις (patterns).
# ------------------------------------------------------
def split_dataset_non_iid(X, y, num_users=10):
    """
    Διανέμει τα δεδομένα (X, y) σε num_users χρήστες με non-IID τρόπο,
    έτσι ώστε κάθε χρήστης να έχει δείγματα αποκλειστικά από 2 κλάσεις.
    Για παράδειγμα, μπορούμε να έχουμε τους ακόλουθους "pairs" κλάσεων:
        user 0 -> κλάσεις (0,1)
        user 1 -> κλάσεις (2,3)
        user 2 -> κλάσεις (4,5)
        user 3 -> κλάσεις (6,7)
        user 4 -> κλάσεις (8,9)
        user 5 -> κλάσεις (0,1)
        user 6 -> κλάσεις (2,3)
        user 7 -> κλάσεις (4,5)
        user 8 -> κλάσεις (6,7)
        user 9 -> κλάσεις (8,9)

    Έτσι μοιράζουμε 10 κλάσεις σε ζεύγη, επαναλαμβάνοντας για να έχουμε 10 χρήστες συνολικά.
    Επιστρέφει λίστα: (X_sub, y_sub) για τον κάθε χρήστη.
    """

    pairs = [(0,1), (2,3), (4,5), (6,7), (8,9),
             (0,1), (2,3), (4,5), (6,7), (8,9)]
    X = np.array(X)
    y = np.array(y)

    user_data_splits = []
    for user_idx in range(num_users):
        cls_pair = pairs[user_idx]
        mask = np.isin(y, cls_pair)
        X_sub = X[mask]
        y_sub = y[mask]
        user_data_splits.append((X_sub, y_sub))

    return user_data_splits


# ------------------------------------------------------
# 2. Dataset & Dataloader (για τοπική χρήση)
# ------------------------------------------------------
class MNISTCsvNonIIDUser:
    """
    Κάθε χρήστης έχει τα δικά του (X_sub, y_sub) από συγκεκριμένες κλάσεις (non-IID).
    Θα φτιάχνουμε DataLoader για τον καθένα.
    """
    def __init__(self, X_array, y_array):
        self.X = X_array
        self.y = y_array
        self.n_samples = len(y_array)

        X_tensors = torch.tensor(self.X, dtype=torch.float32)
        y_tensors = torch.tensor(self.y, dtype=torch.long)

        X_tensors = X_tensors.reshape(-1, 1, 28, 28)
        self.dataset = TensorDataset(X_tensors, y_tensors)

    def get_dataloader(self, batch_size=32, shuffle=True):
        return DataLoader(self.dataset, batch_size=batch_size, shuffle=shuffle)


# ------------------------------------------------------
# 3. Ορισμός ενός απλού CNN (όπως πριν)
# ------------------------------------------------------
class SimpleCNN(nn.Module):
    def __init__(self, num_classes=10):
        super(SimpleCNN, self).__init__()

        self.conv1 = nn.Conv2d(in_channels=1, out_channels=32, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(in_channels=32, out_channels=64, kernel_size=3, padding=1)
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)

        self.fc1 = nn.Linear(64 * 7 * 7, 128)
        self.fc2 = nn.Linear(128, num_classes)

        self.relu = nn.ReLU()

    def forward(self, x):
        x = self.conv1(x)
        x = self.relu(x)
        x = self.pool(x)

        x = self.conv2(x)
        x = self.relu(x)
        x = self.pool(x)

        x = x.view(x.size(0), -1)
        x = self.fc1(x)
        x = self.relu(x)

        x = self.fc2(x)
        return x


# ------------------------------------------------------
# 4. Συναρτήσεις Τοπικής Εκπαίδευσης & Αξιολόγησης
# ------------------------------------------------------
def train_one_epoch_local(model, dataloader, criterion, optimizer, device):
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


def evaluate_global(model, X_test, y_test, criterion, device, batch_size=64):
    model.eval()
    running_loss = 0.0
    total = 0
    correct = 0

    X_tensors = torch.tensor(X_test, dtype=torch.float32).reshape(-1, 1, 28, 28)
    y_tensors = torch.tensor(y_test, dtype=torch.long)
    test_loader = DataLoader(TensorDataset(X_tensors, y_tensors), batch_size=batch_size, shuffle=False)

    with torch.no_grad():
        for images, labels in test_loader:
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


# ------------------------------------------------------
# 5. Ομοσπονδιακό Training Loop (FedAvg) σε non-IID χρήστες
# ------------------------------------------------------
def fedavg_training_non_iid(users_dataloaders, model, criterion, device, lr=0.01,
                            global_rounds=5, local_epochs=1, test_data=None):


    global_params = {name: p.data.clone() for name, p in model.named_parameters()}

    global_test_losses = []
    global_test_accs = []
    # ------------------ ADDED LINES FOR GLOBAL TRAIN LOSS ------------------
    global_train_losses = []
    # ----------------------------------------------------------------------

    for r in range(global_rounds):
        print(f"\n--- Global Round {r+1}/{global_rounds} ---")

        local_params_list = []
        local_sizes = []

        # ------------------ ADDED LINES FOR GLOBAL TRAIN LOSS ------------------
        round_train_loss = 0.0
        round_train_total = 0
        # ----------------------------------------------------------------------

        for user_idx, loader in enumerate(users_dataloaders):
            local_model = SimpleCNN(num_classes=10).to(device)
            for name, p in local_model.named_parameters():
                p.data = global_params[name].clone()

            optimizer = optim.Adam(local_model.parameters(), lr=lr)

            local_loss = 0.0
            for _ in range(local_epochs):
                temp_loss, temp_acc = train_one_epoch_local(local_model, loader, criterion, optimizer, device)
                local_loss = temp_loss

            local_params = {name: p.data.clone() for name, p in local_model.named_parameters()}
            dataset_size = len(loader.dataset)

            local_params_list.append(local_params)
            local_sizes.append(dataset_size)

            # ------------------ ADDED LINES FOR GLOBAL TRAIN LOSS ------------------
            round_train_loss += local_loss * dataset_size
            round_train_total += dataset_size
            # ----------------------------------------------------------------------

        total_data_points = sum(local_sizes)
        for name in global_params.keys():
            temp = torch.zeros_like(global_params[name])
            for i, local_p in enumerate(local_params_list):
                temp += (local_sizes[i] / total_data_points) * local_p[name]
            global_params[name] = temp.clone()

        for name, p in model.named_parameters():
            p.data = global_params[name].clone()

        # ------------------ ADDED LINES FOR GLOBAL TRAIN LOSS ------------------
        avg_train_loss = round_train_loss / round_train_total
        global_train_losses.append(avg_train_loss)
        # ----------------------------------------------------------------------

        if test_data is not None:
            test_loss, test_acc = evaluate_global(model, test_data[0], test_data[1], criterion, device)
            global_test_losses.append(test_loss)
            global_test_accs.append(test_acc)
            print(f"[After Round {r+1}] Test Loss: {test_loss:.4f}, Test Acc: {test_acc:.2f}%")
            print(f"[After Round {r+1}] Train Loss (aggregated): {avg_train_loss:.4f}")

    # ------------------ ADDED LINES FOR PLOTTING GLOBAL TRAIN LOSS ------------------
    rounds_range = range(1, global_rounds + 1)
    plt.figure()
    plt.plot(rounds_range, global_train_losses, marker='o', label='Train Loss')
    plt.title('Global Training Loss (non-IID)')
    plt.xlabel('Global Round')
    plt.ylabel('Loss')
    plt.grid(True)
    plt.legend()
    plt.show()
    # ----------------------------------------------------------------------

    return global_test_losses, global_test_accs


# ------------------------------------------------------
# 6. Κύρια Συνάρτηση
# ------------------------------------------------------
if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Using device:", device)

    train_csv = "mnist_train.csv"
    test_csv = "mnist_test.csv"

    df_train = pd.read_csv(train_csv, header=None, skiprows=1).values
    y_train = df_train[:, 0].astype(np.int64)
    X_train = df_train[:, 1:].astype(np.float32) / 255.0

    df_test = pd.read_csv(test_csv, header=None, skiprows=1).values
    y_test = df_test[:, 0].astype(np.int64)
    X_test = df_test[:, 1:].astype(np.float32) / 255.0

    num_users = 10
    user_splits = split_dataset_non_iid(X_train, y_train, num_users=num_users)

    # (Original lines: create user_dataloaders with batch_size=32)
    user_dataloaders = []
    for (X_sub, y_sub) in user_splits:
        user_obj = MNISTCsvNonIIDUser(X_sub, y_sub)
        loader = user_obj.get_dataloader(batch_size=32, shuffle=True)
        user_dataloaders.append(loader)

    global_model = SimpleCNN(num_classes=10).to(device)
    criterion = nn.CrossEntropyLoss()

    # The original code only varied learning_rates. Now we also add two batch sizes.
    batch_sizes = [32, 64]
    learning_rates = [0.01, 0.001]
    global_rounds = 5
    local_epochs = 1

    for bsz in batch_sizes:

        # Re‐create user_dataloaders for this new batch size
        user_dataloaders = []
        for (X_sub, y_sub) in user_splits:
            user_obj = MNISTCsvNonIIDUser(X_sub, y_sub)
            loader = user_obj.get_dataloader(batch_size=bsz, shuffle=True)
            user_dataloaders.append(loader)

        for lr in learning_rates:
            print(f"\n=== FedAvg με non-IID, bsz={bsz}, LR={lr}, Global Rounds={global_rounds}, Local Epochs={local_epochs} ===")
            fed_model = SimpleCNN(num_classes=10).to(device)
            with torch.no_grad():
                for p_fed, p_init in zip(fed_model.parameters(), global_model.parameters()):
                    p_fed.copy_(p_init)

            test_losses, test_accs = fedavg_training_non_iid(
                users_dataloaders=user_dataloaders,
                model=fed_model,
                criterion=criterion,
                device=device,
                lr=lr,
                global_rounds=global_rounds,
                local_epochs=local_epochs,
                test_data=(X_test, y_test)
            )

            rounds_range = range(1, global_rounds + 1)

            # PLOT Test Accuracy
            plt.figure()
            plt.plot(rounds_range, test_accs, marker='o', label='Test Accuracy')
            plt.title(f'FedAvg non-IID (bsz={bsz}, LR={lr}), Test Accuracy')
            plt.xlabel('Global Round')
            plt.ylabel('Accuracy (%)')
            plt.grid(True)
            plt.legend()
            plt.show()

    print("\nΤέλος πειράματος για non-IID σενάριο με 10 χρήστες.")
