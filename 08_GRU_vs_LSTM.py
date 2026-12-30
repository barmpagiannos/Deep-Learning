# -*- coding: utf-8 -*-
"""
08. Gated Recurrent Unit — GRU (και σύγκριση με LSTM)
Ενότητα σημειώσεων: 6b

Υλοποίηση GRU και δίκαιη σύγκριση με LSTM ως προς παραμέτρους, ταχύτητα και ακρίβεια πρόβλεψης.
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
# 2. Δημιουργία ίδιας χρονοσειράς με το Μάθημα 6α (seq_len=60)
# ==============================================================================
t = np.linspace(0, 100, 2000, dtype=np.float32)
signal = (
    np.sin(t)
    + 0.5 * np.sin(2.0 * t)
    + 0.3 * np.cos(0.4 * t)
    + 0.05 * np.random.randn(len(t)).astype(np.float32)
)

def create_sequences(data, seq_len=60):
    X, y = [], []
    for i in range(len(data) - seq_len):
        X.append(data[i : i + seq_len])
        y.append(data[i + seq_len])
    X = np.array(X)[:, :, np.newaxis]  # shape: [samples, seq_len, 1]
    y = np.array(y)[:, np.newaxis]     # shape: [samples, 1]
    return X, y

seq_len = 60
X, y = create_sequences(signal, seq_len=seq_len)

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
# 3. Ορισμός αρχιτεκτονικών GRU & LSTM (ίδιο hidden_size για δίκαιη σύγκριση)
# ==============================================================================
class SimpleGRU(nn.Module):
    def __init__(self, input_size=1, hidden_size=32, num_layers=1):
        super().__init__()
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.gru = nn.GRU(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
        )
        self.fc = nn.Linear(hidden_size, 1)

    def forward(self, x):
        # Σε αντίθεση με το LSTM, το GRU δέχεται ΜΟΝΟ το hidden state (h0)
        h0 = torch.zeros(self.num_layers, x.size(0), self.hidden_size, device=x.device)
        out, hn = self.gru(x, h0)
        return self.fc(out[:, -1, :])


class SimpleLSTM(nn.Module):
    def __init__(self, input_size=1, hidden_size=32, num_layers=1):
        super().__init__()
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
        )
        self.fc = nn.Linear(hidden_size, 1)

    def forward(self, x):
        h0 = torch.zeros(self.num_layers, x.size(0), self.hidden_size, device=x.device)
        c0 = torch.zeros(self.num_layers, x.size(0), self.hidden_size, device=x.device)
        out, (hn, cn) = self.lstm(x, (h0, c0))
        return self.fc(out[:, -1, :])


# ==============================================================================
# 4. Συνάρτηση εκπαίδευσης & αξιολόγησης (κοινή για τα δύο μοντέλα)
# ==============================================================================
def train_and_evaluate(model, name, epochs=25, lr=5e-3, max_grad_norm=1.0):
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    train_losses, test_losses = [], []

    t0 = time.perf_counter()
    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0
        for bx, by in train_loader:
            bx, by = bx.to(device), by.to(device)
            optimizer.zero_grad()
            loss = criterion(model(bx), by)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
            optimizer.step()
            running_loss += loss.item() * bx.size(0)

        train_loss = running_loss / len(train_loader.dataset)
        train_losses.append(train_loss)

        model.eval()
        test_loss = 0.0
        with torch.no_grad():
            for bx, by in test_loader:
                bx, by = bx.to(device), by.to(device)
                test_loss += criterion(model(bx), by).item() * bx.size(0)
        test_loss /= len(test_loader.dataset)
        test_losses.append(test_loss)

    elapsed = time.perf_counter() - t0
    print(f"[{name:4s}] Παράμετροι: {n_params:,} | Χρόνος: {elapsed:.2f} s | Τελικό Test MSE: {test_losses[-1]:.5f}")
    return {"train_losses": train_losses, "test_losses": test_losses, "time": elapsed, "params": n_params}


# ==============================================================================
# 5. Εκπαίδευση & σύγκριση GRU vs LSTM
# ==============================================================================
torch.manual_seed(42)
gru_model = SimpleGRU(input_size=1, hidden_size=32, num_layers=1).to(device)
gru_res = train_and_evaluate(gru_model, "GRU", epochs=25, lr=5e-3)

torch.manual_seed(42)
lstm_model = SimpleLSTM(input_size=1, hidden_size=32, num_layers=1).to(device)
lstm_res = train_and_evaluate(lstm_model, "LSTM", epochs=25, lr=5e-3)


# ==============================================================================
# 6. Προβλέψεις 1-step-ahead & multi-step rollout
# ==============================================================================
def predict_rollout(model, start_window, steps=150):
    model.eval()
    preds = []
    window = start_window.clone().to(device)
    with torch.no_grad():
        for _ in range(steps):
            nxt = model(window)
            preds.append(nxt.item())
            window = torch.cat([window[:, 1:, :], nxt.unsqueeze(1)], dim=1)
    return np.array(preds)

with torch.no_grad():
    gru_1step = gru_model(torch.from_numpy(X_test).to(device)).cpu().numpy().ravel()
    lstm_1step = lstm_model(torch.from_numpy(X_test).to(device)).cpu().numpy().ravel()

forecast_steps = 150
start_win = torch.from_numpy(X_test[0:1])
gru_multi = predict_rollout(gru_model, start_win, steps=forecast_steps)
lstm_multi = predict_rollout(lstm_model, start_win, steps=forecast_steps)


# ==============================================================================
# 7. Οπτικοποίηση σύγκρισης GRU vs LSTM
# ==============================================================================
fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))

# Test MSE curves
axes[0].plot(gru_res["test_losses"], label="GRU Test MSE", linewidth=1.8)
axes[0].plot(lstm_res["test_losses"], "--", label="LSTM Test MSE", linewidth=1.8)
axes[0].set_title("Test MSE ανά Epoch")
axes[0].set_xlabel("Epoch")
axes[0].legend()
axes[0].grid(alpha=0.3)

# 1-step-ahead
axes[1].plot(y_test.ravel()[:120], color="black", alpha=0.6, label="Πραγματικό", linewidth=2)
axes[1].plot(gru_1step[:120], label="GRU", linewidth=1.4)
axes[1].plot(lstm_1step[:120], "--", label="LSTM", linewidth=1.4)
axes[1].set_title("Πρόβλεψη 1 βήμα μπροστά")
axes[1].legend()
axes[1].grid(alpha=0.3)

# Multi-step rollout
axes[2].plot(y_test.ravel()[:forecast_steps], color="black", alpha=0.6, label="Πραγματικό", linewidth=2)
axes[2].plot(gru_multi, label="GRU", linewidth=1.4)
axes[2].plot(lstm_multi, "--", label="LSTM", linewidth=1.4)
axes[2].set_title(f"Αυτόνομη πρόβλεψη {forecast_steps} βημάτων")
axes[2].legend()
axes[2].grid(alpha=0.3)

plt.tight_layout()
plt.show()
