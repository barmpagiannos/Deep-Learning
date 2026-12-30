# -*- coding: utf-8 -*-
"""
03. Neural Network — NN (σε NumPy & PyTorch)
Ενότητα σημειώσεων: 2

Νευρωνικό δίκτυο με 1 κρυφό επίπεδο για το πρόβλημα XOR σε NumPy (χειροκίνητο backprop) και PyTorch Autograd.
Πηγή: [] Deep Learning.ipynb ([]_deep_learning.py)
"""

# ==============================================================================
# 1. Εισαγωγή βιβλιοθηκών & δεδομένα (XOR)
# ==============================================================================
import numpy as np
import torch
import matplotlib.pyplot as plt

np.random.seed(42)
torch.manual_seed(42)

# Είσοδοι (4 δείγματα, 2 χαρακτηριστικά) και στόχοι XOR
X = np.array([
    [0, 0],
    [0, 1],
    [1, 0],
    [1, 1]
], dtype=np.float32)

y = np.array([[0], [1], [1], [0]], dtype=np.float32)


# ==============================================================================
# 2. Συναρτήσεις ενεργοποίησης (Sigmoid, Tanh, ReLU) & Παράγωγοι
# ==============================================================================
def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-z))

def sigmoid_deriv(a):
    return a * (1.0 - a)

def tanh_fn(z):
    return np.tanh(z)

def tanh_deriv(a):
    return 1.0 - a ** 2

def relu(z):
    return np.maximum(0.0, z)

def relu_deriv(z):
    return (z > 0).astype(np.float32)

# Γρήγορη οπτικοποίηση των 3 βασικών ενεργοποιήσεων
z_vals = np.linspace(-5, 5, 200)
plt.figure(figsize=(10, 3))
for idx, (label, vals, color) in enumerate([
    ("Sigmoid", sigmoid(z_vals), "#0275d8"),
    ("Tanh",    tanh_fn(z_vals), "#5cb85c"),
    ("ReLU",    relu(z_vals),    "#d9534f"),
]):
    plt.subplot(1, 3, idx + 1)
    plt.plot(z_vals, vals, color=color, linewidth=2)
    plt.title(label)
    plt.axhline(0, color="gray", linewidth=0.5)
    plt.axvline(0, color="gray", linewidth=0.5)
    plt.grid(alpha=0.3)
plt.tight_layout()
plt.show()


# ==============================================================================
# 3. Νευρωνικό Δίκτυο σε NumPy (1 κρυφό επίπεδο) — Χειροκίνητο Backprop
# ==============================================================================
class SimpleNN:
    def __init__(self, n_in=2, n_hidden=4, n_out=1, lr=0.5):
        self.lr = lr
        self.W1 = np.random.randn(n_in, n_hidden).astype(np.float32) * 0.5
        self.b1 = np.zeros((1, n_hidden), dtype=np.float32)
        self.W2 = np.random.randn(n_hidden, n_out).astype(np.float32) * 0.5
        self.b2 = np.zeros((1, n_out), dtype=np.float32)
        self.loss_history = []

    def forward(self, X):
        # Κρυφό επίπεδο (Tanh)
        self.z1 = X @ self.W1 + self.b1
        self.a1 = tanh_fn(self.z1)
        # Επίπεδο εξόδου (Sigmoid για πιθανότητα 0..1)
        self.z2 = self.a1 @ self.W2 + self.b2
        self.y_hat = sigmoid(self.z2)
        return self.y_hat

    def backward(self, X, y):
        N = y.shape[0]
        # Κλίσεις στο επίπεδο εξόδου (MSE Loss)
        dz2 = ((self.y_hat - y) / N) * sigmoid_deriv(self.y_hat)
        dW2 = self.a1.T @ dz2
        db2 = np.sum(dz2, axis=0, keepdims=True)

        # Διάδοση σφάλματος πίσω στο κρυφό επίπεδο
        da1 = dz2 @ self.W2.T
        dz1 = da1 * tanh_deriv(self.a1)
        dW1 = X.T @ dz1
        db1 = np.sum(dz1, axis=0, keepdims=True)

        # Ενημέρωση βαρών (Gradient Descent)
        self.W2 -= self.lr * dW2
        self.b2 -= self.lr * db2
        self.W1 -= self.lr * dW1
        self.b1 -= self.lr * db1

    def fit(self, X, y, epochs=3000):
        for _ in range(epochs):
            y_hat = self.forward(X)
            loss = 0.5 * np.mean((y_hat - y) ** 2)
            self.loss_history.append(loss)
            self.backward(X, y)

nn_np = SimpleNN(n_in=2, n_hidden=4, n_out=1, lr=1.0)
nn_np.fit(X, y, epochs=3000)

probs_np = nn_np.forward(X)
print("=== NumPy NN (XOR) ===")
for i in range(4):
    print(f"In: {X[i].astype(int)} | Target: {int(y[i,0])} | Prob: {probs_np[i,0]:.4f} | Pred: {int(probs_np[i,0] >= 0.5)}")
print()


# ==============================================================================
# 4. Το ίδιο δίκτυο σε PyTorch με Autograd (Αυτόματη Παραγώγιση)
# ==============================================================================
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Active PyTorch device:", device)

X_t = torch.tensor(X, device=device)
y_t = torch.tensor(y, device=device)

# Ορισμός παραμέτρων με requires_grad=True ώστε το PyTorch να κρατάει το γράφο
W1 = (torch.randn(2, 4, device=device) * 0.5).requires_grad_(True)
b1 = torch.zeros(1, 4, device=device, requires_grad=True)
W2 = (torch.randn(4, 1, device=device) * 0.5).requires_grad_(True)
b2 = torch.zeros(1, 1, device=device, requires_grad=True)

lr = 1.0
epochs = 3000
loss_history_pt = []

for _ in range(epochs):
    # Forward pass
    a1 = torch.tanh(X_t @ W1 + b1)
    y_hat = torch.sigmoid(a1 @ W2 + b2)
    loss = 0.5 * torch.mean((y_hat - y_t) ** 2)
    loss_history_pt.append(loss.item())

    # Αυτόματο backpropagation
    loss.backward()

    # Ενημέρωση βαρών χωρίς να καταγραφεί στο autograd graph
    with torch.no_grad():
        for p in (W1, b1, W2, b2):
            p -= lr * p.grad
            p.grad.zero_()  # Μηδενισμός gradients πριν την επόμενη εποχή

with torch.no_grad():
    probs_pt = torch.sigmoid(torch.tanh(X_t @ W1 + b1) @ W2 + b2).cpu().numpy()

print("\n=== PyTorch Autograd NN (XOR) ===")
for i in range(4):
    print(f"In: {X[i].astype(int)} | Target: {int(y[i,0])} | Prob: {probs_pt[i,0]:.4f} | Pred: {int(probs_pt[i,0] >= 0.5)}")


# ==============================================================================
# 5. Οπτικοποίηση: Loss Curves & Decision Boundaries (NumPy vs PyTorch)
# ==============================================================================
xx, yy = np.meshgrid(np.linspace(-0.5, 1.5, 200), np.linspace(-0.5, 1.5, 200))
grid_np = np.c_[xx.ravel(), yy.ravel()].astype(np.float32)

zz_np = nn_np.forward(grid_np).reshape(xx.shape)

with torch.no_grad():
    grid_t = torch.tensor(grid_np, device=device)
    zz_pt = torch.sigmoid(torch.tanh(grid_t @ W1 + b1) @ W2 + b2).cpu().numpy().reshape(xx.shape)

fig, axes = plt.subplots(2, 2, figsize=(10, 8))

# Loss curves
axes[0, 0].plot(nn_np.loss_history, color="#0275d8")
axes[0, 0].set_title("NumPy NN - Loss")
axes[0, 0].set_xlabel("Epoch")
axes[0, 0].set_ylabel("MSE Loss")
axes[0, 0].grid(alpha=0.3)

axes[0, 1].plot(loss_history_pt, color="#5cb85c")
axes[0, 1].set_title("PyTorch Autograd - Loss")
axes[0, 1].set_xlabel("Epoch")
axes[0, 1].grid(alpha=0.3)

# Decision boundaries
for ax, zz, title in [
    (axes[1, 0], zz_np, "NumPy NN - Decision Boundary"),
    (axes[1, 1], zz_pt, "PyTorch Autograd - Decision Boundary"),
]:
    ax.contourf(xx, yy, zz, levels=[0, 0.5, 1], alpha=0.3, colors=["#d9534f", "#5cb85c"])
    ax.scatter(X[:, 0], X[:, 1], c=y.ravel(), cmap="RdYlGn", s=120, edgecolors="k")
    ax.set_title(title)
    ax.set_xlabel("x1")
    ax.set_ylabel("x2")

plt.tight_layout()
plt.show()
