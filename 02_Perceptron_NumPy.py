# -*- coding: utf-8 -*-
"""
02. Perceptron σε NumPy (Forward Pass & Backpropagation)
Ενότητα σημειώσεων: 1

Υλοποίηση Perceptron από το μηδέν σε NumPy με Sigmoid, MSE Loss και Backpropagation (AND, OR, XOR).
Πηγή: [] Deep Learning.ipynb ([]_deep_learning.py)
"""

# ==============================================================================
# 1. Εισαγωγή βιβλιοθηκών & δεδομένα (AND, OR, XOR)
# ==============================================================================
import numpy as np
import matplotlib.pyplot as plt

np.random.seed(42)

# Είσοδοι (4 δείγματα, 2 χαρακτηριστικά)
X = np.array([
    [0, 0],
    [0, 1],
    [1, 0],
    [1, 1]
], dtype=np.float32)

# Στόχοι για τις λογικές πύλες
y_and = np.array([[0], [0], [0], [1]], dtype=np.float32)
y_or  = np.array([[0], [1], [1], [1]], dtype=np.float32)
y_xor = np.array([[0], [1], [1], [0]], dtype=np.float32)

# ==============================================================================
# 2. Συνάρτηση ενεργοποίησης (Sigmoid) & Παράγωγος
# ==============================================================================
def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-z))

def sigmoid_derivative(a):
    # Όπου a = sigmoid(z), η παράγωγος είναι a * (1 - a)
    return a * (1.0 - a)

# ==============================================================================
# 3. Κλάση Perceptron: Forward Pass, Loss & Backpropagation
# ==============================================================================
class Perceptron:
    def __init__(self, n_features, lr=0.5):
        self.lr = lr
        self.w = np.random.randn(n_features, 1) * 0.5
        self.b = np.zeros((1, 1))
        self.loss_history = []

    def forward(self, X):
        self.X = X
        self.z = X @ self.w + self.b
        self.y_hat = sigmoid(self.z)
        return self.y_hat

    def compute_loss(self, y):
        # Mean Squared Error (MSE)
        return 0.5 * np.mean((self.y_hat - y) ** 2)

    def backward(self, y):
        N = y.shape[0]
        # Chain rule
        dL_dy = (self.y_hat - y) / N
        dy_dz = sigmoid_derivative(self.y_hat)
        dz = dL_dy * dy_dz

        dw = self.X.T @ dz
        db = np.sum(dz, axis=0, keepdims=True)

        # Gradient Descent update
        self.w -= self.lr * dw
        self.b -= self.lr * db

    def fit(self, X, y, epochs=2000):
        for _ in range(epochs):
            self.forward(X)
            loss = self.compute_loss(y)
            self.loss_history.append(loss)
            self.backward(y)

    def predict(self, X):
        return (self.forward(X) >= 0.5).astype(int)

# ==============================================================================
# 4. Εκπαίδευση & Οπτικοποίηση (AND, OR, XOR)
# ==============================================================================
gates = [("AND", y_and), ("OR", y_or), ("XOR", y_xor)]
fig, axes = plt.subplots(2, 3, figsize=(13, 7))

for col, (name, y) in enumerate(gates):
    model = Perceptron(n_features=2, lr=1.0)
    model.fit(X, y, epochs=2000)
    preds = model.predict(X)
    probs = model.forward(X)

    print(f"=== {name} ===")
    for i in range(4):
        print(f"In: {X[i].astype(int)} | Target: {int(y[i,0])} | Prob: {probs[i,0]:.3f} | Pred: {preds[i,0]}")
    print()

    # Πάνω σειρά: Loss Curve
    ax_loss = axes[0, col]
    ax_loss.plot(model.loss_history, color="#0275d8")
    ax_loss.set_title(f"{name} - Loss")
    ax_loss.set_xlabel("Epoch")
    ax_loss.set_ylabel("MSE Loss")
    ax_loss.grid(alpha=0.3)

    # Κάτω σειρά: Decision Boundary
    ax_db = axes[1, col]
    xx, yy = np.meshgrid(np.linspace(-0.5, 1.5, 200), np.linspace(-0.5, 1.5, 200))
    grid = np.c_[xx.ravel(), yy.ravel()]
    zz = model.forward(grid).reshape(xx.shape)

    ax_db.contourf(xx, yy, zz, levels=[0, 0.5, 1], alpha=0.3, colors=["#d9534f", "#5cb85c"])
    ax_db.scatter(X[:, 0], X[:, 1], c=y.ravel(), cmap="RdYlGn", s=120, edgecolors="k")
    ax_db.set_title(f"{name} - Decision Boundary")
    ax_db.set_xlabel("x1")
    ax_db.set_ylabel("x2")

plt.tight_layout()
plt.show()
