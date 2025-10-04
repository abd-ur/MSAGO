from src.optim.msago import MSAGO
from src.utils.helpers import optimizer_memory
import pandas as pd
import urllib.request
import os
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import train_test_split
from torch.utils.data import TensorDataset, DataLoader
import time

# ======================
# Device (CPU only)
# ======================
device = torch.device("cpu")

# # ======================
# # Download Adult Income Dataset
# # ======================
# train_url = "https://archive.ics.uci.edu/ml/machine-learning-databases/adult/adult.data"
# test_url = "https://archive.ics.uci.edu/ml/machine-learning-databases/adult/adult.test"
# os.makedirs("data", exist_ok=True)
train_file = "data/adult.data"
test_file = "data/adult.test"

# if not os.path.exists(train_file):
#     print("Downloading training data...")
#     urllib.request.urlretrieve(train_url, train_file)

# if not os.path.exists(test_file):
#     print("Downloading test data...")
#     urllib.request.urlretrieve(test_url, test_file)

column_names = [
    "age", "workclass", "fnlwgt", "education", "education-num",
    "marital-status", "occupation", "relationship", "race", "sex",
    "capital-gain", "capital-loss", "hours-per-week", "native-country", "income"
]

train_data = pd.read_csv(train_file, names=column_names, na_values=" ?", skipinitialspace=True)
test_data = pd.read_csv(test_file, names=column_names, na_values=" ?", skipinitialspace=True, skiprows=1)

# ======================
# Preprocessing
# ======================
# Combine for consistent encoding
full_data = pd.concat([train_data, test_data], axis=0)

# Fill missing categorical values with mode
for col in full_data.select_dtypes(include='object').columns:
    full_data[col] = full_data[col].fillna(full_data[col].mode()[0])

# Label encode categorical features
categorical_cols = full_data.select_dtypes(include='object').columns.drop("income")
encoders = {col: LabelEncoder() for col in categorical_cols}
for col in categorical_cols:
    full_data[col] = encoders[col].fit_transform(full_data[col])

full_data["income"] = full_data["income"].str.replace('.', '', regex=False).str.strip()

# Encode target
target_encoder = LabelEncoder()
full_data["income"] = target_encoder.fit_transform(full_data["income"])

# Split back into train/test
train_data = full_data.iloc[:train_data.shape[0]]
test_data = full_data.iloc[train_data.shape[0]:]

X_train = train_data.drop("income", axis=1).values.astype(float)
y_train = train_data["income"].values.astype(int)
X_test = test_data.drop("income", axis=1).values.astype(float)
y_test = test_data["income"].values.astype(int)

# Standardize numeric features
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# Convert to PyTorch tensors
X_train_tensor = torch.tensor(X_train, dtype=torch.float32)
y_train_tensor = torch.tensor(y_train, dtype=torch.long)
X_test_tensor = torch.tensor(X_test, dtype=torch.float32)
y_test_tensor = torch.tensor(y_test, dtype=torch.long)

train_dataset = TensorDataset(X_train_tensor, y_train_tensor)
test_dataset = TensorDataset(X_test_tensor, y_test_tensor)

train_loader = DataLoader(train_dataset, batch_size=128, shuffle=True)
test_loader = DataLoader(test_dataset, batch_size=128, shuffle=False)

# ======================
# Small MLP Model
# ======================
class AdultMLP(nn.Module):
    def __init__(self, input_dim):
        super(AdultMLP, self).__init__()
        self.fc1 = nn.Linear(input_dim, 64)
        self.fc2 = nn.Linear(64, 32)
        self.fc3 = nn.Linear(32, 2)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(0.3)

    def forward(self, x):
        x = self.relu(self.fc1(x))
        x = self.dropout(x)
        x = self.relu(self.fc2(x))
        x = self.fc3(x)
        return x

def train_and_evaluate(optimizer_name, optimizer_class, model, epochs=10):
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
input_dim = X_train.shape[1]
optimizers = {
    'MSAGO': lambda params: MSAGO(params, lr=0.001),
    "SGD": lambda params: optim.SGD(params, lr=0.01, momentum=0.9),
    "Adam": lambda params: optim.Adam(params, lr=0.001),
    "RMSprop": lambda params: optim.RMSprop(params, lr=0.001),
    "Adagrad": lambda params: optim.Adagrad(params, lr=0.001)

}

for name, opt in optimizers.items():
    train_and_evaluate(name, opt, AdultMLP(input_dim))


