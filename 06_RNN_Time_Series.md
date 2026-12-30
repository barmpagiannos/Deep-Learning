# 06. Recurrent Neural Networks — RNN (Πρόβλεψη Χρονοσειρών)

| Πεδίο | Πληροφορία |
|---|---|
| **Ενότητα σημειώσεων** | `5` — Αναδρομικά Νευρωνικά Δίκτυα (Ακολουθίες) |
| **Αρχείο κώδικα** | [06_RNN_Time_Series.py](06_RNN_Time_Series.py) |
| **Dataset** | Συνθετική χρονοσειρά: $\sin(t) + 0.5\sin(2t) + \text{noise}$ (1600 σημεία) |
| **Hardware** | CPU / GPU (γρήγορη εκτέλεση) |
| **Βιβλιοθήκες** | `numpy`, `torch`, `matplotlib` |

---

## Στόχος

Πρόβλεψη επόμενης τιμής σε μια χρονοσειρά με **Vanilla RNN** (`nn.RNN`), σωστό **χρονικό train/test split** (χωρίς data leakage), **gradient clipping** κατά το **BPTT** και σύγκριση **1-step-ahead** vs **αυτόνομου multi-step rollout**.

## Θεωρία & Βασικές Έννοιες

- **Κρυφή κατάσταση (hidden state)**: μεταφέρει μνήμη από το παρελθόν: $h_t = \tanh(W_{ih} x_t + W_{hh} h_{t-1} + b)$.
- **Χρονικός διαχωρισμός**: σε χρονοσειρές δεν κάνουμε τυχαίο shuffle πριν το split — κρατάμε το πρώτο 80% για train και το τελευταίο 20% για test.
- **BPTT & Gradient Clipping**: η `clip_grad_norm_(..., max_grad_norm=1.0)` προστατεύει από exploding gradients.
- **1-step-ahead vs Multi-step rollout**: στην αυτόνομη πρόβλεψη, το μοντέλο τροφοδοτεί πίσω τις δικές του προβλέψεις, οπότε τα σφάλματα συσσωρεύονται.

## Ροή Εκτέλεσης

1. **Δημιουργία σήματος & sliding windows**: `t = linspace(0, 80, 1600)`, `seq_len=30` → `[samples, 30, 1]`.
2. **Χρονικό split**: 80% train / 20% test (`shuffle=True` μόνο στο `train_loader`).
3. **Κλάση `SimpleRNN`**: `nn.RNN(1, 32, num_layers=1, nonlinearity="tanh", batch_first=True)` + `Linear(32, 1)` στο τελευταίο βήμα `out[:, -1, :]`.
4. **Εκπαίδευση**: `MSELoss`, `Adam(lr=1e-2)`, 25 epochs με καταγραφή της μέσης νόρμας gradient πριν το clipping.
5. **Αξιολόγηση**: 1-step-ahead στο test set & αυτόνομο rollout `120` βημάτων.

## Κύριες Υπερπαράμετροι

| Παράμετρος | Τιμή | Σημασία |
|---|---|---|
| `seq_len` | `30` | Μήκος παραθύρου εισόδου |
| `hidden_size` | `32` | Μέγεθος κρυφής κατάστασης $h_t$ |
| `batch_size` | `64` | Μέγεθος mini-batch |
| `lr` / `epochs` | `1e-2` / `25` | Ρυθμός μάθησης (`Adam`) & εποχές |
| `max_grad_norm` | `1.0` | Κατώφλι gradient clipping |
| `forecast_steps` | `120` | Βήματα αυτόνομης πρόβλεψης |

## Τι Παράγει

- **Κονσόλα**: σχήματα `X_train/X_test`, πλήθος παραμέτρων, Train/Test MSE & `Avg Grad Norm` ανά 5 epochs.
- **Γράφημα (`2 × 2`)**: MSE Loss curve, Μέση Νόρμα Gradient (πριν το clipping), 1-step-ahead πρόβλεψη και multi-step rollout.

## Εκτέλεση & Απαιτήσεις

```bash
pip install numpy torch matplotlib
python 06_RNN_Time_Series.py
```

## Προτάσεις Πειραματισμού

- Αύξησε το `seq_len` σε `60–80` και παρατήρησε αν το απλό RNN δυσκολεύεται περισσότερο σε σχέση με το επόμενο μάθημα (LSTM).
- Δοκίμασε `nonlinearity="relu"` με και χωρίς gradient clipping για να δεις τη συμπεριφορά της νόρμας gradient.

---

[← Προηγούμενο: 05. CNN σε CIFAR-10](05_CNN_CIFAR10.md) · [Ευρετήριο (README.md)](README.md) · [Επόμενο: 07. LSTM (Χρονοσειρές) →](07_LSTM_Time_Series.md)
