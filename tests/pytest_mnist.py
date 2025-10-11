from src.optim.msago import MSAGO
from src.utils.helpers import optimizer_memory
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
import time

# ======================
# Device (CPU only)
# ======================
device = torch.device("cpu")

import gzip
import numpy as np
import torch
from torch.utils.data import TensorDataset, DataLoader

def load_mnist_images(filename):
    with gzip.open(filename, 'rb') as f:
        data = np.frombuffer(f.read(), np.uint8, offset=16)  # skip header
    data = data.reshape(-1, 28*28)  # flatten
    data = data.astype(np.float32) / 255.0  # normalize
    return data

def load_mnist_labels(filename):
    with gzip.open(filename, 'rb') as f:
        labels = np.frombuffer(f.read(), np.uint8, offset=8)  # skip header
    return labels

X_train = load_mnist_images("data/train-images-idx3-ubyte.gz")
y_train = load_mnist_labels("data/train-labels-idx1-ubyte.gz")
X_test = load_mnist_images("data/t10k-images-idx3-ubyte.gz")
y_test = load_mnist_labels("data/t10k-labels-idx1-ubyte.gz")


X_train_tensor = torch.tensor(X_train, dtype=torch.float32)
y_train_tensor = torch.tensor(y_train, dtype=torch.long)
X_test_tensor = torch.tensor(X_test, dtype=torch.float32)
y_test_tensor = torch.tensor(y_test, dtype=torch.long)

train_dataset = TensorDataset(X_train_tensor, y_train_tensor)
test_dataset = TensorDataset(X_test_tensor, y_test_tensor)

train_loader = DataLoader(train_dataset, batch_size=128, shuffle=True)
test_loader = DataLoader(test_dataset, batch_size=128, shuffle=False)


# ======================
# Small MLP Model for MNIST
# ======================
class MNISTMLP(nn.Module):
    def __init__(self, input_dim=28*28):
        super(MNISTMLP, self).__init__()
        self.fc1 = nn.Linear(input_dim, 128)
        self.fc2 = nn.Linear(128, 64)
        self.fc3 = nn.Linear(64, 10)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(0.3)

    def forward(self, x):
        x = x.view(x.size(0), -1)  # Flatten
        x = self.relu(self.fc1(x))
        x = self.dropout(x)
        x = self.relu(self.fc2(x))
        x = self.fc3(x)
        return x

# ======================
# Training and Evaluation Function
# ======================
def train_and_evaluate(optimizer_name, optimizer_class, model, epochs=20):
    print(f"\n=== Testing {optimizer_name} ===")
    model = model.to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optimizer_class(model.parameters())

    mem_before = optimizer_memory(optimizer)
    start_time = time.time()

    # Training loop
    for epoch in range(epochs):
        model.train()
        running_loss = 0.0
        for inputs, labels in train_loader:
            inputs, labels = inputs.to(device), labels.to(device)

            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            running_loss += loss.item()

    train_time = time.time() - start_time

    # Evaluate accuracy
    model.eval()
    correct, total = 0, 0
    with torch.no_grad():
        for inputs, labels in test_loader:
            inputs, labels = inputs.to(device), labels.to(device)
            outputs = model(inputs)
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()

    accuracy = 100 * correct / total
    mem_after = optimizer_memory(optimizer)

    print(f"Optimizer: {optimizer_name}")
    print(f"Accuracy: {accuracy:.2f}%")
    print(f"Training Time: {train_time:.2f} sec")
    print(f"Optimizer Memory Before: {mem_before:.5f} MB")
    print(f"Optimizer Memory After:  {mem_after:.5f} MB")

# ======================
# Run Experiments
# ======================
input_dim = 28*28
optimizers = {
    'MSAGO': lambda params: MSAGO(params, lr=0.001),
    "SGD": lambda params: optim.SGD(params, lr=0.01, momentum=0.9),
    "Adam": lambda params: optim.Adam(params, lr=0.001),
    "RMSprop": lambda params: optim.RMSprop(params, lr=0.001),
    "Adagrad": lambda params: optim.Adagrad(params, lr=0.001)
}

for name, opt in optimizers.items():
    train_and_evaluate(name, opt, MNISTMLP(input_dim))
