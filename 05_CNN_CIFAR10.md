# 05. Convolutional Neural Networks — CNN (PyTorch & CIFAR-10)

| Πεδίο | Πληροφορία |
|---|---|
| **Ενότητα σημειώσεων** | `4` — Συνελικτικά Νευρωνικά Δίκτυα (Computer Vision) |
| **Αρχείο κώδικα** | [05_CNN_CIFAR10.py](05_CNN_CIFAR10.py) |
| **Dataset** | `CIFAR-10` (50.000 train / 10.000 test, έγχρωμες RGB $3 \times 32 \times 32$, 10 κλάσεις) |
| **Hardware** | Συνιστάται GPU (T4 / CUDA) |
| **Βιβλιοθήκες** | `torch`, `torchvision`, `numpy`, `matplotlib` |

---

## Στόχος

Κατασκευή ενός **CNN** για έγχρωμες εικόνες (`CIFAR-10`) με **Data Augmentation**, **BatchNorm2d**, **Dropout2d**, `weight_decay`, **CosineAnnealingLR** και οπτικοποίηση των πρώτων εκπαιδευμένων φίλτρων `3 × 3 RGB`.

## Θεωρία & Βασικές Έννοιες

- **Συνέλιξη (`Conv2d`)**: εκμεταλλεύεται τη χωρική δομή των εικόνων με κοινόχρηστα φίλτρα (πολύ λιγότερες παράμετροι από MLP).
- **Data Augmentation**: `RandomHorizontalFlip(0.5)` και `RandomCrop(32, padding=4)` μόνο στο train set για καλύτερη γενίκευση.
- **`MaxPool2d(2, 2)`**: υποδιπλασιάζει ύψος και πλάτος σε κάθε block (`32→16→8→4`).
- **`CosineAnnealingLR`**: μειώνει ομαλά το learning rate κατά μήκος των εποχών.

## Αρχιτεκτονική `SimpleCNN`

- **Block 1**: `2 × (Conv2d(3/32→32, 3×3, p=1) + BN + ReLU)` → `MaxPool(2)` → `Dropout2d(0.1)` → `[32, 16, 16]`
- **Block 2**: `2 × (Conv2d(32/64→64, 3×3, p=1) + BN + ReLU)` → `MaxPool(2)` → `Dropout2d(0.2)` → `[64, 8, 8]`
- **Block 3**: `Conv2d(64→128, 3×3, p=1) + BN + ReLU` → `MaxPool(2)` → `Dropout2d(0.25)` → `[128, 4, 4]`
- **Classifier**: `Flatten (2048)` → `Linear(2048, 256) + BN1d + ReLU + Dropout(0.4)` → `Linear(256, 10)`

## Κύριες Υπερπαράμετροι

| Παράμετρος | Τιμή | Σημασία |
|---|---|---|
| `mean / std` | `(0.4914, 0.4822, 0.4465)` / `(0.2470, 0.2435, 0.2616)` | Κανονικοποίηση ανά κανάλι RGB |
| `batch_size` | `128` | Μέγεθος batch (`num_workers=2`, `pin_memory=True`) |
| `epochs` | `10` | Πλήθος εποχών |
| `optimizer` | `Adam(lr=1e-3, weight_decay=1e-4)` | Βελτιστοποίηση με L2 regularization |
| `scheduler` | `CosineAnnealingLR(T_max=10)` | Μείωση learning rate |

## Τι Παράγει

- **Κονσόλα**: πλήθος παραμέτρων, κλάσεις CIFAR-10, `Train/Test Loss & Acc` ανά epoch και συνολικός χρόνος.
- **Γράφημα 1 (`1 × 2`)**: Loss & Accuracy curves.
- **Γράφημα 2 (`2 × 5`)**: 10 απο-κανονικοποιημένες έγχρωμες εικόνες test με πρόβλεψη (`P`) και αληθή ετικέτα (`T`).
- **Γράφημα 3 (`2 × 8`)**: τα πρώτα 16 εκπαιδευμένα `3 × 3` RGB φίλτρα του `Conv1`.

## Εκτέλεση & Απαιτήσεις

```bash
pip install torch torchvision numpy matplotlib
python 05_CNN_CIFAR10.py
```

> **Σημείωση για Windows**: στις γραμμές δημιουργίας `DataLoader` υπάρχει `num_workers=2`. Αν τρέξεις το αρχείο τοπικά σε Windows εκτός Colab/Jupyter και εμφανιστεί `RuntimeError` multiprocessing, άλλαξε το `num_workers=2` σε `num_workers=0`.

## Προτάσεις Πειραματισμού

- Αύξησε τα `epochs` σε `25–30` σε GPU για να δεις σημαντικά υψηλότερο test accuracy.
- Πρόσθεσε ένα δεύτερο `Conv2d(128, 128)` στο Block 3 ή `RandomRotation` στο augmentation.

---

[← Προηγούμενο: 04. MLP σε MNIST](04_MLP_MNIST.md) · [Ευρετήριο (README.md)](README.md) · [Επόμενο: 06. RNN (Χρονοσειρές) →](06_RNN_Time_Series.md)
