# -*- coding: utf-8 -*-
"""
05. Convolutional Neural Networks — CNN (PyTorch & CIFAR-10)
Ενότητα σημειώσεων: 4

Συνελικτικό Νευρωνικό Δίκτυο (3 Conv Blocks) με Data Augmentation και CosineAnnealingLR στο CIFAR-10.
Πηγή: [] Deep Learning.ipynb ([]_deep_learning.py)
"""

# ==============================================================================
# 1. Εισαγωγή βιβλιοθηκών & έλεγχος hardware (CPU / T4 GPU)
# ==============================================================================
import time
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
import matplotlib.pyplot as plt
import numpy as np

torch.manual_seed(42)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Active device:", device)
if device.type == "cuda":
    print("GPU:", torch.cuda.get_device_name(0))


# ==============================================================================
# 2. Φόρτωση CIFAR-10 με Data Augmentation & Normalization
# ==============================================================================
# Μέσες τιμές και τυπικές αποκλίσεις ανά κανάλι (R, G, B) για το CIFAR-10
mean = (0.4914, 0.4822, 0.4465)
std  = (0.2470, 0.2435, 0.2616)

train_transform = transforms.Compose([
    transforms.RandomHorizontalFlip(p=0.5),
    transforms.RandomCrop(32, padding=4),
    transforms.ToTensor(),
    transforms.Normalize(mean, std)
])

test_transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize(mean, std)
])

train_ds = datasets.CIFAR10(root="./data", train=True, download=True, transform=train_transform)
test_ds  = datasets.CIFAR10(root="./data", train=False, download=True, transform=test_transform)

batch_size = 128
train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=2, pin_memory=True)
test_loader  = DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=2, pin_memory=True)

classes = train_ds.classes
print(f"Train samples: {len(train_ds)} | Test samples: {len(test_ds)}")
print("Classes:", classes)


# ==============================================================================
# 3. Ορισμός αρχιτεκτονικής CNN (3 Conv Blocks + Classifier)
# ==============================================================================
class SimpleCNN(nn.Module):
    def __init__(self, num_classes=10):
        super().__init__()
        # Feature Extraction (μεταβολές διαστάσεων: 3x32x32 -> 32x16x16 -> 64x8x8 -> 128x4x4)
        self.features = nn.Sequential(
            # Block 1
            nn.Conv2d(in_channels=3, out_channels=32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.Conv2d(32, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2),  # 32x32 -> 16x16
            nn.Dropout2d(0.1),

            # Block 2
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.Conv2d(64, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2),  # 16x16 -> 8x8
            nn.Dropout2d(0.2),

            # Block 3
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2),  # 8x8 -> 4x4
            nn.Dropout2d(0.25),
        )

        # Classification Head
        self.classifier = nn.Sequential(
            nn.Flatten(),                           # 128 * 4 * 4 = 2048
            nn.Linear(128 * 4 * 4, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.Dropout(0.4),
            nn.Linear(256, num_classes)
        )

    def forward(self, x):
        x = self.features(x)
        x = self.classifier(x)
        return x

model = SimpleCNN(num_classes=10).to(device)
total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
print(f"Συνολικές εκπαιδεύσιμες παράμετροι: {total_params:,}")


# ==============================================================================
# 4. Συνάρτηση απώλειας (Loss), Optimizer (Adam) & LR Scheduler
# ==============================================================================
epochs = 10
criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)


# ==============================================================================
# 5. Βρόχος εκπαίδευσης (Training Loop) & αξιολόγησης (Evaluation)
# ==============================================================================
def train_one_epoch(model, loader, criterion, optimizer, device):
    model.train()
    running_loss, correct, total = 0.0, 0, 0

    for x, y in loader:
        x, y = x.to(device), y.to(device)

        optimizer.zero_grad()
        logits = model(x)
        loss = criterion(logits, y)
        loss.backward()
        optimizer.step()

        running_loss += loss.item() * x.size(0)
        preds = logits.argmax(dim=1)
        correct += (preds == y).sum().item()
        total += y.size(0)

    return running_loss / total, correct / total


@torch.no_grad()
def evaluate(model, loader, criterion, device):
    model.eval()
    running_loss, correct, total = 0.0, 0, 0

    for x, y in loader:
        x, y = x.to(device), y.to(device)
        logits = model(x)
        loss = criterion(logits, y)

        running_loss += loss.item() * x.size(0)
        preds = logits.argmax(dim=1)
        correct += (preds == y).sum().item()
        total += y.size(0)

    return running_loss / total, correct / total


history = {"train_loss": [], "test_loss": [], "train_acc": [], "test_acc": []}

t0 = time.perf_counter()
for epoch in range(1, epochs + 1):
    tr_loss, tr_acc = train_one_epoch(model, train_loader, criterion, optimizer, device)
    te_loss, te_acc = evaluate(model, test_loader, criterion, device)
    scheduler.step()

    history["train_loss"].append(tr_loss)
    history["test_loss"].append(te_loss)
    history["train_acc"].append(tr_acc)
    history["test_acc"].append(te_acc)

    print(f"Epoch {epoch:2d}/{epochs} | "
          f"Train Loss: {tr_loss:.4f}, Acc: {tr_acc*100:.2f}% | "
          f"Test Loss: {te_loss:.4f}, Acc: {te_acc*100:.2f}%")

print(f"\nΣυνολικός χρόνος εκπαίδευσης: {time.perf_counter() - t0:.2f} s")


# ==============================================================================
# 6. Οπτικοποίηση: Loss / Accuracy, προβλέψεις & φίλτρα του 1ου Conv layer
# ==============================================================================
fig, axes = plt.subplots(1, 2, figsize=(11, 4))

axes[0].plot(range(1, epochs + 1), history["train_loss"], marker="o", label="Train")
axes[0].plot(range(1, epochs + 1), history["test_loss"], marker="o", label="Test")
axes[0].set_title("Cross-Entropy Loss (CIFAR-10)")
axes[0].set_xlabel("Epoch")
axes[0].legend()
axes[0].grid(alpha=0.3)

axes[1].plot(range(1, epochs + 1), [a * 100 for a in history["train_acc"]], marker="o", label="Train")
axes[1].plot(range(1, epochs + 1), [a * 100 for a in history["test_acc"]], marker="o", label="Test")
axes[1].set_title("Accuracy (%)")
axes[1].set_xlabel("Epoch")
axes[1].legend()
axes[1].grid(alpha=0.3)

plt.tight_layout()
plt.show()

# Δείγμα προβλέψεων σε 10 εικόνες (με απο-κανονικοποίηση για σωστά χρώματα)
def unnormalize(img_tensor):
    img = img_tensor.numpy().transpose((1, 2, 0))
    img = np.array(std) * img + np.array(mean)
    return np.clip(img, 0, 1)

model.eval()
images, labels = next(iter(test_loader))
with torch.no_grad():
    preds = model(images.to(device)).argmax(dim=1).cpu()

fig, axes = plt.subplots(2, 5, figsize=(12, 5))
for i, ax in enumerate(axes.ravel()):
    ax.imshow(unnormalize(images[i]))
    color = "green" if preds[i] == labels[i] else "red"
    ax.set_title(f"P: {classes[preds[i]]}\nT: {classes[labels[i]]}", color=color, fontsize=9)
    ax.axis("off")

plt.tight_layout()
plt.show()

# Οπτικοποίηση των 16 πρώτων 3x3 φίλτρων που έμαθε το 1ο Conv2d layer
filters = model.features[0].weight.detach().cpu().clone()
filters = (filters - filters.min()) / (filters.max() - filters.min() + 1e-8)

fig, axes = plt.subplots(2, 8, figsize=(10, 2.8))
for i, ax in enumerate(axes.ravel()):
    ax.imshow(filters[i].permute(1, 2, 0).numpy())
    ax.axis("off")
plt.suptitle("Πρώτα 16 εκπαιδευμένα φίλτρα (Conv1: 3x3 RGB)")
plt.tight_layout()
plt.show()
