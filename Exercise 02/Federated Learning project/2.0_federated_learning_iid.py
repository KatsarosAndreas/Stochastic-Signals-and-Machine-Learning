import pandas as pd
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, TensorDataset
import matplotlib.pyplot as plt
import random

# Γενική λίστα για train loss (χρησιμοποιείται στη fedavg_training_iid)
global_train_losses = []

# ------------------------------------------------------
# 1. Διαμοιρασμός (IID) σε 10 χρήστες
# ------------------------------------------------------
def split_dataset_iid(X, y, num_users=10):
    """
    Διανέμει τα δεδομένα (X, y) σε num_users χρήστες με IID τρόπο:
    - Τυχαία αναδιάταξη των δειγμάτων
    - Ομοιόμορφη κατανομή σε κάθε χρήστη
    Επιστρέφει λίστα όπου το i-οστό στοιχείο είναι (X_i, y_i).
    """
    N = len(y)
    indices = list(range(N))
    random.shuffle(indices)

    split_size = N // num_users
    user_data_splits = []
    start = 0
    for _ in range(num_users):
        end = start + split_size
        subset_indices = indices[start:end]
        start = end
        X_sub = X[subset_indices]
        y_sub = y[subset_indices]
        user_data_splits.append((X_sub, y_sub))

    return user_data_splits

# ------------------------------------------------------
# 2. Κλάση που αναπαριστά έναν χρήστη MNIST IID
# ------------------------------------------------------
class MNISTCsvIIDUser:
    """
    Αντί για έναν ενιαίο Dataset, φτιάχνουμε κλάση για κάθε χρήστη,
    όπου αποθηκεύονται τα δικά του δεδομένα και δημιουργείται DataLoader.
    """
    def __init__(self, X_array, y_array):
        self.X = X_array
        self.y = y_array
        self.n_samples = len(self.y)

        X_tensors = torch.tensor(self.X, dtype=torch.float32)
        y_tensors = torch.tensor(self.y, dtype=torch.long)

        # Μετασχηματισμός σε [B, 1, 28, 28]
        X_tensors = X_tensors.reshape(-1, 1, 28, 28)
        self.dataset = TensorDataset(X_tensors, y_tensors)

    def get_dataloader(self, batch_size=32, shuffle=True):
        return DataLoader(self.dataset, batch_size=batch_size, shuffle=shuffle)

# ------------------------------------------------------
# 3. Ένα απλό CNN (LeNet-style) για MNIST
# ------------------------------------------------------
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
# 4. Συναρτήσεις τοπικής εκπαίδευσης & αξιολόγησης
# ------------------------------------------------------
def train_one_epoch_local(model, dataloader, criterion, optimizer, device):
    """
    Εκτελεί 1 εποχή τοπικής εκπαίδευσης (για έναν χρήστη).
    Επιστρέφει μέσο loss και accuracy στο τοπικό σετ.
    """
    model.train()
    running_loss = 0.0
    total = 0
    correct = 0

    for images, labels in dataloader:
        images, labels = images.to(device), labels.to(device)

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
    """
    Αξιολόγηση σε ένα κεντρικό (global) test set.
    Υπολογίζει loss και accuracy.
    """
    model.eval()
    running_loss = 0.0
    total = 0
    correct = 0

    X_tensors = torch.tensor(X_test, dtype=torch.float32).reshape(-1, 1, 28, 28)
    y_tensors = torch.tensor(y_test, dtype=torch.long)
    test_loader = DataLoader(TensorDataset(X_tensors, y_tensors), batch_size=batch_size, shuffle=False)

    with torch.no_grad():
        for images, labels in test_loader:
            images, labels = images.to(device), labels.to(device)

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
# 5. FedAvg Εκπαίδευση σε IID Χρήστες
# ------------------------------------------------------
def fedavg_training_iid(users_dataloaders, model, criterion, device, lr=0.01,
                        global_rounds=5, local_epochs=1, test_data=None):
    """
    Εκπαιδεύει το μοντέλο ομοσπονδιακά (FedAvg) σε χρήστες με IID δεδομένα.
    - users_dataloaders: λίστα DataLoader για κάθε χρήστη
    - model: το αρχικό κοινό μοντέλο
    - test_data: (X_test, y_test) για global evaluation
    Επιστρέφει λίστες με test losses και accuracies ανά global γύρο.
    """
    global global_train_losses
    global_train_losses.clear()

    global_test_losses = []
    global_test_accs = []

    # Αποθηκεύουμε τα αρχικά βάρη του global μοντέλου
    global_params = {name: p.data.clone() for name, p in model.named_parameters()}

    for r in range(global_rounds):
        print(f"\n--- Global Round {r + 1}/{global_rounds} ---")

        local_params_list = []
        local_sizes = []

        # Εκπαίδευση σε κάθε χρήστη ξεχωριστά
        for user_idx, loader in enumerate(users_dataloaders):
            local_model = SimpleCNN(num_classes=10).to(device)
            for name, p in local_model.named_parameters():
                p.data = global_params[name].clone()

            optimizer = optim.Adam(local_model.parameters(), lr=lr)

            for _ in range(local_epochs):
                train_one_epoch_local(local_model, loader, criterion, optimizer, device)

            local_params = {name: p.data.clone() for name, p in local_model.named_parameters()}
            dataset_size = len(loader.dataset)
            local_params_list.append(local_params)
            local_sizes.append(dataset_size)

        # FedAvg: Ενημέρωση παγκόσμιων παραμέτρων
        total_data_points = sum(local_sizes)
        for name in global_params.keys():
            temp = torch.zeros_like(global_params[name])
            for i, local_p in enumerate(local_params_list):
                temp += (local_sizes[i] / total_data_points) * local_p[name]
            global_params[name] = temp.clone()

        for name, p in model.named_parameters():
            p.data = global_params[name].clone()

        # Υπολογισμός global train loss (σε όλα τα τοπικά δεδομένα)
        combined_X = []
        combined_y = []
        for loader in users_dataloaders:
            combined_X.append(loader.dataset.tensors[0].cpu().numpy())
            combined_y.append(loader.dataset.tensors[1].cpu().numpy())
        combined_X = np.concatenate(combined_X, axis=0)
        combined_y = np.concatenate(combined_y, axis=0)

        train_loss, _ = evaluate_global(model, combined_X, combined_y, criterion, device)
        global_train_losses.append(train_loss)

        # Αξιολόγηση σε test set, αν υπάρχει
        if test_data is not None:
            test_loss, test_acc = evaluate_global(model, test_data[0], test_data[1], criterion, device)
            global_test_losses.append(test_loss)
            global_test_accs.append(test_acc)
            print(f"[After Round {r + 1}] Test Loss: {test_loss:.4f}, Test Acc: {test_acc:.2f}%")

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

    # Διαχωρισμός σε 10 χρήστες
    num_users = 10
    user_splits = split_dataset_iid(X_train, y_train, num_users=num_users)

    # Αρχική δημιουργία DataLoaders (π.χ. με batch_size=32)
    user_dataloaders = []
    for (X_sub, y_sub) in user_splits:
        user_obj = MNISTCsvIIDUser(X_sub, y_sub)
        loader = user_obj.get_dataloader(batch_size=32, shuffle=True)
        user_dataloaders.append(loader)

    global_model = SimpleCNN(num_classes=10).to(device)
    criterion = nn.CrossEntropyLoss()

    # Διαφορετικά batch_size και learning_rate
    batch_sizes = [32, 64]
    learning_rates = [0.01, 0.001]
    global_rounds = 5
    local_epochs = 1

    for bsz in batch_sizes:
        # Αναδημιουργία των user_dataloaders με το νέο batch_size
        user_dataloaders = []
        for (X_sub, y_sub) in user_splits:
            user_obj = MNISTCsvIIDUser(X_sub, y_sub)
            loader = user_obj.get_dataloader(batch_size=bsz, shuffle=True)
            user_dataloaders.append(loader)

        for lr in learning_rates:
            print(f"\n=== FedAvg με IID, bsz={bsz}, LR={lr}, Global Rounds={global_rounds}, Local Epochs={local_epochs} ===")

            fed_model = SimpleCNN(num_classes=10).to(device)
            with torch.no_grad():
                for p_fed, p_init in zip(fed_model.parameters(), global_model.parameters()):
                    p_fed.copy_(p_init)

            test_losses, test_accs = fedavg_training_iid(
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

            # Γράφημα Train & Test Loss
            plt.figure()
            plt.plot(rounds_range, global_train_losses, marker='o', label='Train Loss')
            plt.plot(rounds_range, test_losses, marker='x', label='Test Loss')
            plt.title(f'FedAvg IID (bsz={bsz}, LR={lr}) - Train & Test Loss')
            plt.xlabel('Global Round')
            plt.ylabel('Loss')
            plt.grid(True)
            plt.legend()
            plt.show()

            # Γράφημα Test Accuracy
            plt.figure()
            plt.plot(rounds_range, test_accs, marker='o', label='Test Accuracy')
            plt.title(f'FedAvg IID (bsz={bsz}, LR={lr}), Test Accuracy')
            plt.xlabel('Global Round')
            plt.ylabel('Accuracy (%)')
            plt.grid(True)
            plt.legend()
            plt.show()

    print("\nΤέλος πειράματος για IID σενάριο με 10 χρήστες.")
