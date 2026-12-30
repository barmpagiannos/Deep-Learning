# -*- coding: utf-8 -*-
"""
06. Recurrent Neural Networks — RNN (Πρόβλεψη Χρονοσειρών)
Ενότητα σημειώσεων: 5

Απλό RNN σε PyTorch με Gradient Clipping για πρόβλεψη χρονοσειράς (1-step-ahead & multi-step rollout).
Πηγή: [] Deep Learning.ipynb ([]_deep_learning.py)
"""

# ==============================================================================
# 1. Εισαγωγή βιβλιοθηκών & έλεγχος hardware (CPU / T4 GPU)
# ==============================================================================
import time
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
import matplotlib.pyplot as plt

torch.manual_seed(42)
np.random.seed(42)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Active device:", device)
if device.type == "cuda":
    print("GPU:", torch.cuda.get_device_name(0))


# ==============================================================================
# 2. Δημιουργία χρονοσειράς (ημιτονοειδές σήμα με λίγο θόρυβο) & sliding windows
# ==============================================================================
t = np.linspace(0, 80, 1600, dtype=np.float32)
signal = np.sin(t) + 0.5 * np.sin(2.0 * t) + 0.05 * np.random.randn(len(t)).astype(np.float32)

def create_sequences(data, seq_len=30):
    X, y = [], []
    for i in range(len(data) - seq_len):
        X.append(data[i : i + seq_len])
        y.append(data[i + seq_len])
    X = np.array(X)[:, :, np.newaxis]  # shape: [samples, seq_len, 1]
    y = np.array(y)[:, np.newaxis]     # shape: [samples, 1]
    return X, y

seq_len = 30
X, y = create_sequences(signal, seq_len=seq_len)

# Χρονικός διαχωρισμός (ΟΧΙ τυχαίο shuffle σε χρονοσειρές!)
split_idx = int(len(X) * 0.8)
X_train, y_train = X[:split_idx], y[:split_idx]
X_test,  y_test  = X[split_idx:], y[split_idx:]

train_loader = DataLoader(
    TensorDataset(torch.from_numpy(X_train), torch.from_numpy(y_train)),
    batch_size=64,
    shuffle=True,
)
test_loader = DataLoader(
    TensorDataset(torch.from_numpy(X_test), torch.from_numpy(y_test)),
    batch_size=64,
    shuffle=False,
)

print(f"X_train: {X_train.shape} | X_test: {X_test.shape}")


# ==============================================================================
# 3. Ορισμός αρχιτεκτονικής RNN (nn.RNN + Linear head)
# ==============================================================================
class SimpleRNN(nn.Module):
    def __init__(self, input_size=1, hidden_size=32, num_layers=1):
        super().__init__()
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        # batch_first=True -> είσοδος με σχήμα [batch, seq_len, input_size]
        self.rnn = nn.RNN(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            nonlinearity="tanh",
            batch_first=True,
        )
        self.fc = nn.Linear(hidden_size, 1)

    def forward(self, x):
        h0 = torch.zeros(self.num_layers, x.size(0), self.hidden_size, device=x.device)
        out, _ = self.rnn(x, h0)       # out: [batch, seq_len, hidden_size]
        last_hidden = out[:, -1, :]    # κρατάμε το τελευταίο χρονικό βήμα
        return self.fc(last_hidden)

model = SimpleRNN(input_size=1, hidden_size=32, num_layers=1).to(device)
total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
print(f"Συνολικές εκπαιδεύσιμες παράμετροι: {total_params:,}")


# ==============================================================================
# 4. Συνάρτηση απώλειας (MSE), Optimizer (Adam) & Gradient Clipping
# ==============================================================================
criterion = nn.MSELoss()
optimizer = torch.optim.Adam(model.parameters(), lr=1e-2)
max_grad_norm = 1.0  # Προστασία από exploding gradients κατά το BPTT


# ==============================================================================
# 5. Βρόχος εκπαίδευσης (Training Loop) & παρακολούθηση gradient norm
# ==============================================================================
epochs = 25
train_losses, test_losses, grad_norms = [], [], []

t0 = time.perf_counter()
for epoch in range(1, epochs + 1):
    model.train()
    running_loss, epoch_norms = 0.0, []

    for bx, by in train_loader:
        bx, by = bx.to(device), by.to(device)

        optimizer.zero_grad()
        pred = model(bx)
        loss = criterion(pred, by)
        loss.backward()  # Backpropagation Through Time (BPTT)

        # Gradient clipping & καταγραφή της νόρμας για εποπτεία
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
        epoch_norms.append(norm.item())

        optimizer.step()
        running_loss += loss.item() * bx.size(0)

    train_loss = running_loss / len(train_loader.dataset)
    train_losses.append(train_loss)
    grad_norms.append(np.mean(epoch_norms))

    model.eval()
    test_loss = 0.0
    with torch.no_grad():
        for bx, by in test_loader:
            bx, by = bx.to(device), by.to(device)
            test_loss += criterion(model(bx), by).item() * bx.size(0)
    test_loss /= len(test_loader.dataset)
    test_losses.append(test_loss)

    if epoch % 5 == 0 or epoch == 1:
        print(f"Epoch {epoch:2d}/{epochs} | Train MSE: {train_loss:.5f} | "
              f"Test MSE: {test_loss:.5f} | Avg Grad Norm: {grad_norms[-1]:.3f}")

print(f"\nΣυνολικός χρόνος εκπαίδευσης: {time.perf_counter() - t0:.2f} s")


# ==============================================================================
# 6. Αξιολόγηση: 1-step-ahead & multi-step (autoregressive) πρόβλεψη
# ==============================================================================
model.eval()
with torch.no_grad():
    # One-step-ahead σε όλο το test set
    one_step_preds = model(torch.from_numpy(X_test).to(device)).cpu().numpy().ravel()

    # Multi-step rollout: ξεκινάμε από ένα πραγματικό παράθυρο και ταΐζουμε πίσω τις ίδιες τις προβλέψεις μας
    forecast_steps = 120
    window = torch.from_numpy(X_test[0:1]).to(device)  # [1, seq_len, 1]
    multi_step_preds = []
    for _ in range(forecast_steps):
        nxt = model(window)                            # [1, 1]
        multi_step_preds.append(nxt.item())
        nxt_step = nxt.unsqueeze(1)                    # [1, 1, 1]
        window = torch.cat([window[:, 1:, :], nxt_step], dim=1)


# ==============================================================================
# 7. Οπτικοποίηση αποτελεσμάτων
# ==============================================================================
fig, axes = plt.subplots(2, 2, figsize=(12, 7.5))

# Loss curve
axes[0, 0].plot(range(1, epochs + 1), train_losses, label="Train MSE")
axes[0, 0].plot(range(1, epochs + 1), test_losses, label="Test MSE")
axes[0, 0].set_title("MSE Loss ανά Epoch")
axes[0, 0].set_xlabel("Epoch")
axes[0, 0].legend()
axes[0, 0].grid(alpha=0.3)

# Gradient norm
axes[0, 1].plot(range(1, epochs + 1), grad_norms, color="#d9534f")
axes[0, 1].set_title("Μέση Νόρμα Gradient (πριν το clipping)")
axes[0, 1].set_xlabel("Epoch")
axes[0, 1].grid(alpha=0.3)

# One-step-ahead prediction
axes[1, 0].plot(y_test.ravel()[:150], label="Πραγματικό σήμα", linewidth=1.8)
axes[1, 0].plot(one_step_preds[:150], "--", label="RNN (1-step-ahead)", linewidth=1.5)
axes[1, 0].set_title("Πρόβλεψη 1 βήμα μπροστά (Test set)")
axes[1, 0].legend()
axes[1, 0].grid(alpha=0.3)

# Multi-step autoregressive rollout
axes[1, 1].plot(y_test.ravel()[:forecast_steps], label="Πραγματικό σήμα", linewidth=1.8)
axes[1, 1].plot(multi_step_preds, "--", label="RNN (multi-step rollout)", linewidth=1.5)
axes[1, 1].set_title(f"Αυτόνομη πρόβλεψη {forecast_steps} βημάτων")
axes[1, 1].legend()
axes[1, 1].grid(alpha=0.3)

plt.tight_layout()
plt.show()
