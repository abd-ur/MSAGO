# src/datasets.py
import os
import pandas as pd
import torch
from torch.utils.data import DataLoader, TensorDataset
from torchvision import datasets, transforms
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import train_test_split

# CIFAR-10 Dataset
def load_cifar(batch_size=128, download=True):
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
    ])
    trainset = datasets.CIFAR10(root='./data', train=True,
                                download=download, transform=transform)
    testset = datasets.CIFAR10(root='./data', train=False,
                               download=download, transform=transform)
    train_loader = DataLoader(trainset, batch_size=batch_size, shuffle=True)
    test_loader = DataLoader(testset, batch_size=batch_size, shuffle=False)
    return train_loader, test_loader

# Adult Income Dataset
def load_adult_income(batch_size=64, data_dir='./data/adult'):
    os.makedirs(data_dir, exist_ok=True)
    csv_file = os.path.join(data_dir, 'adult.csv')

    if not os.path.isfile(csv_file):
        url = "https://archive.ics.uci.edu/ml/machine-learning-databases/adult/adult.data"
        df = pd.read_csv(url, header=None, na_values=' ?')
        df.to_csv(csv_file, index=False)
    else:
        df = pd.read_csv(csv_file, header=None, na_values=' ?')
    columns = [
        "age", "workclass", "fnlwgt", "education", "education-num",
        "marital-status", "occupation", "relationship", "race", "sex",
        "capital-gain", "capital-loss", "hours-per-week", "native-country", "income"
    ]
    df.columns = columns
    df.dropna(inplace=True)

    #Encode categorical features
    cat_cols = df.select_dtypes(include=['object']).columns
    cat_cols = cat_cols.drop('income')
    for col in cat_cols:
        df[col] = LabelEncoder().fit_transform(df[col])
    #Removing Dots
    df["income"] = full_data["income"].str.replace('.', '', regex=False).str.strip()
    #Encode target
    df['income'] = LabelEncoder().fit_transform(df['income'])

    X = df.drop('income', axis=1).values.astype(float)
    y = df['income'].values.astype(int)

    scaler = StandardScaler()
    X = scaler.fit_transform(X)

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

    X_train = torch.tensor(X_train, dtype=torch.float32)
    y_train = torch.tensor(y_train, dtype=torch.long)
    X_test = torch.tensor(X_test, dtype=torch.float32)
    y_test = torch.tensor(y_test, dtype=torch.long)

    train_loader = DataLoader(TensorDataset(X_train, y_train), batch_size=batch_size, shuffle=True)
    test_loader = DataLoader(TensorDataset(X_test, y_test), batch_size=batch_size, shuffle=False)

    return train_loader, test_loader

if __name__ == "__main__":
    train_cifar, test_cifar = load_cifar()
    print("CIFAR-10 loaded:", len(train_cifar.dataset), "train samples")

    train_adult, test_adult = load_adult_income()
    print("Adult Income loaded:", len(train_adult.dataset), "train samples")
