# 04. Multi-Layer Perceptron — MLP (PyTorch & MNIST)

| Πεδίο | Πληροφορία |
|---|---|
| **Ενότητα σημειώσεων** | `3` — Βαθιά Πλήρως Συνδεδεμένα Δίκτυα |
| **Αρχείο κώδικα** | [04_MLP_MNIST.py](04_MLP_MNIST.py) |
| **Dataset** | `MNIST` (60.000 train / 10.000 test, $28 \times 28$ grayscale ψηφία) |
| **Hardware** | CPU ή GPU (κατεβάζει αυτόματα το MNIST στο `./data`) |
| **Βιβλιοθήκες** | `torch`, `torchvision`, `matplotlib` |

---

## Στόχος

Μετάβαση σε πραγματικό σύνολο δεδομένων (**MNIST**) και καθιερωμένη δομή **PyTorch**: `Dataset` / `DataLoader`, `nn.Module`, `BatchNorm1d`, `Dropout`, `CrossEntropyLoss` και `Adam`.

## Θεωρία & Βασικές Έννοιες

- **Κανονικοποίηση MNIST**: `Normalize((0.1307,), (0.3081,))` με βάση το μέσο και την τυπική απόκλιση του dataset.
- **`BatchNorm1d`**: σταθεροποιεί την κατανομή των ενεργοποιήσεων και επιταχύνει τη σύγκλιση.
- **`Dropout(0.25)`**: απενεργοποιεί τυχαία νευρώνες στην εκπαίδευση (`model.train()`) για μείωση overfitting.
- **Logits & `CrossEntropyLoss`**: το τελευταίο `nn.Linear` επιστρέφει ωμά logits (10 κλάσεις) χωρίς `Softmax`, καθώς η `CrossEntropyLoss` εφαρμόζει εσωτερικά `LogSoftmax + NLLLoss`.

## Αρχιτεκτονική & Ροή Εκτέλεσης

1. **Εισαγωγή & device check**: `cuda` / `cpu`, `torch.manual_seed(42)`.
2. **Φόρτωση MNIST**: `ToTensor` + `Normalize`, `DataLoader` με `batch_size=128`.
3. **Κλάση `MLP`**:
   `Flatten (784)` → `Linear(784, 256) + BN + ReLU + Dropout(0.25)` → `Linear(256, 128) + BN + ReLU + Dropout(0.25)` → `Linear(128, 10)`.
4. **Loss & Optimizer**: `CrossEntropyLoss` + `Adam(lr=1e-3)`.
5. **Εκπαίδευση & Αξιολόγηση**: 5 εποχές με εναλλαγή `model.train()` και `model.eval()` (`@torch.no_grad()`).
6. **Οπτικοποίηση**: καμπύλες Loss / Accuracy και πλέγμα `2 × 5` προβλέψεων.

## Κύριες Υπερπαράμετροι

| Παράμετρος | Τιμή | Σημασία |
|---|---|---|
| `h1, h2` | `256, 128` | Διαστάσεις κρυφών επιπέδων |
| `dropout` | `0.25` | Πιθανότητα απόρριψης ενεργοποιήσεων |
| `batch_size` | `128` | Μέγεθος mini-batch |
| `lr` | `1e-3` | Ρυθμός μάθησης (`Adam`) |
| `epochs` | `5` | Πλήθος εποχών εκπαίδευσης |

## Τι Παράγει

- **Κονσόλα**: αρχιτεκτονική δικτύου, πλήθος εκπαιδεύσιμων παραμέτρων, `Train/Test Loss & Acc` ανά epoch και συνολικός χρόνος.
- **Γράφημα 1 (`1 × 2`)**: καμπύλες Cross-Entropy Loss και Accuracy (%).
- **Γράφημα 2 (`2 × 5`)**: δείγμα 10 εικόνων test set με χρωματισμένο τίτλο (πράσινο σωστό, κόκκινο λάθος).

## Εκτέλεση & Απαιτήσεις

```bash
pip install torch torchvision matplotlib
python 04_MLP_MNIST.py
```

> Κατά την πρώτη εκτέλεση απαιτείται σύνδεση στο internet για λήψη του MNIST (~11 MB) στον φάκελο `./data/`.

## Προτάσεις Πειραματισμού

- Δοκίμασε `SGD(lr=0.05, momentum=0.9)` αντί για `Adam` και σύγκρινε τις καμπύλες.
- Δες πώς επηρεάζεται η γενίκευση αν αλλάξεις το `dropout` σε `0.0` ή `0.5`.

---

[← Προηγούμενο: 03. Neural Network (XOR)](03_Neural_Network_XOR.md) · [Ευρετήριο (README.md)](README.md) · [Επόμενο: 05. CNN σε CIFAR-10 →](05_CNN_CIFAR10.md)
