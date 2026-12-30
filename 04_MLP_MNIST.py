# -*- coding: utf-8 -*-
"""
04. Multi-Layer Perceptron — MLP (PyTorch & MNIST)
Ενότητα σημειώσεων: 3

Πολυεπίπεδο Perceptron (MLP) με BatchNorm, ReLU και Dropout σε PyTorch για ταξινόμηση MNIST.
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

torch.manual_seed(42)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Active device:", device)
if device.type == "cuda":
    print("GPU:", torch.cuda.get_device_name(0))


# ==============================================================================
# 2. Φόρτωση δεδομένων MNIST (Dataset & DataLoader)
# ==============================================================================
transform = transforms.Compose([
    transforms.ToTensor(),                      # Μετατροπή [0,255] -> [0.0, 1.0]
    transforms.Normalize((0.1307,), (0.3081,))  # Τυποποίηση (μέσος, τυπική απόκλιση MNIST)
])

train_ds = datasets.MNIST(root="./data", train=True, download=True, transform=transform)
test_ds  = datasets.MNIST(root="./data", train=False, download=True, transform=transform)

batch_size = 128
train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
test_loader  = DataLoader(test_ds, batch_size=batch_size, shuffle=False)

print(f"Train samples: {len(train_ds)} | Test samples: {len(test_ds)}")


# ==============================================================================
# 3. Ορισμός αρχιτεκτονικής MLP (nn.Module + BatchNorm + Dropout)
# ==============================================================================
class MLP(nn.Module):
    def __init__(self, in_features=784, h1=256, h2=128, num_classes=10, dropout=0.25):
        super().__init__()
        self.net = nn.Sequential(
            nn.Flatten(),             # [batch, 1, 28, 28] -> [batch, 784]

            nn.Linear(in_features, h1),
            nn.BatchNorm1d(h1),       # Σταθεροποιεί την κατανομή των activations
            nn.ReLU(),
            nn.Dropout(dropout),      # Μειώνει το overfitting

            nn.Linear(h1, h2),
            nn.BatchNorm1d(h2),
            nn.ReLU(),
            nn.Dropout(dropout),

            nn.Linear(h2, num_classes)  # Ωμά logits (όχι Softmax εδώ — το κάνει η CrossEntropyLoss)
        )

    def forward(self, x):
        return self.net(x)

model = MLP().to(device)
print(model)
total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
print(f"Συνολικές εκπαιδεύσιμες παράμετροι: {total_params:,}")


# ==============================================================================
# 4. Συνάρτηση απώλειας (Loss) & Optimizer (Adam)
# ==============================================================================
criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
# (Εναλλακτικά: torch.optim.SGD(model.parameters(), lr=0.05, momentum=0.9))


# ==============================================================================
# 5. Βρόχος εκπαίδευσης (Training Loop) & αξιολόγησης (Evaluation)
# ==============================================================================
def train_one_epoch(model, loader, criterion, optimizer, device):
    model.train()  # Ενεργοποιεί Dropout & training mode του BatchNorm
    running_loss, correct, total = 0.0, 0, 0

    for x, y in loader:
        x, y = x.to(device), y.to(device)

        optimizer.zero_grad()      # 1. Μηδενισμός gradients
        logits = model(x)          # 2. Forward pass
        loss = criterion(logits, y)# 3. Υπολογισμός loss
        loss.backward()            # 4. Backpropagation
        optimizer.step()           # 5. Ενημέρωση βαρών

        running_loss += loss.item() * x.size(0)
        preds = logits.argmax(dim=1)
        correct += (preds == y).sum().item()
        total += y.size(0)

    return running_loss / total, correct / total


@torch.no_grad()
def evaluate(model, loader, criterion, device):
    model.eval()  # Απενεργοποιεί Dropout & χρησιμοποιεί running stats του BatchNorm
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


epochs = 5
history = {"train_loss": [], "test_loss": [], "train_acc": [], "test_acc": []}

t0 = time.perf_counter()
for epoch in range(1, epochs + 1):
    tr_loss, tr_acc = train_one_epoch(model, train_loader, criterion, optimizer, device)
    te_loss, te_acc = evaluate(model, test_loader, criterion, device)

    history["train_loss"].append(tr_loss)
    history["test_loss"].append(te_loss)
    history["train_acc"].append(tr_acc)
    history["test_acc"].append(te_acc)

    print(f"Epoch {epoch}/{epochs} | "
          f"Train Loss: {tr_loss:.4f}, Acc: {tr_acc*100:.2f}% | "
          f"Test Loss: {te_loss:.4f}, Acc: {te_acc*100:.2f}%")

print(f"\nΣυνολικός χρόνος εκπαίδευσης: {time.perf_counter() - t0:.2f} s")


# ==============================================================================
# 6. Οπτικοποίηση καμπυλών Loss / Accuracy & προβλέψεων
# ==============================================================================
fig, axes = plt.subplots(1, 2, figsize=(11, 4))

axes[0].plot(range(1, epochs + 1), history["train_loss"], marker="o", label="Train")
axes[0].plot(range(1, epochs + 1), history["test_loss"], marker="o", label="Test")
axes[0].set_title("Cross-Entropy Loss")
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

# Δείγμα προβλέψεων σε 10 εικόνες από το test set
model.eval()
images, labels = next(iter(test_loader))
with torch.no_grad():
    preds = model(images.to(device)).argmax(dim=1).cpu()

fig, axes = plt.subplots(2, 5, figsize=(11, 4.5))
for i, ax in enumerate(axes.ravel()):
    ax.imshow(images[i].squeeze(), cmap="gray")
    color = "green" if preds[i] == labels[i] else "red"
    ax.set_title(f"Pred: {preds[i].item()} (True: {labels[i].item()})", color=color)
    ax.axis("off")

plt.tight_layout()
plt.show()
