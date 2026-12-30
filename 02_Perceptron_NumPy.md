# 02. Perceptron σε NumPy (Forward Pass & Backpropagation)

| Πεδίο | Πληροφορία |
|---|---|
| **Ενότητα σημειώσεων** | `1` — Βασικό Μοντέλο Νευρώνα |
| **Αρχείο κώδικα** | [02_Perceptron_NumPy.py](02_Perceptron_NumPy.py) |
| **Dataset** | Λογικές πύλες `AND`, `OR`, `XOR` (4 δείγματα, 2 χαρακτηριστικά) |
| **Hardware** | CPU (ακαριαία εκτέλεση) |
| **Βιβλιοθήκες** | `numpy`, `matplotlib` |

---

## Στόχος

Υλοποίηση ενός απλού **Perceptron** από το μηδέν σε καθαρό NumPy (χωρίς PyTorch/autograd), ώστε να γίνουν απολύτως κατανοητά τα **Forward Pass**, **MSE Loss**, **Chain Rule (Backpropagation)** και **Gradient Descent**, καθώς και το κλασικό όριο της **γραμμικής διαχωρισιμότητας** (`XOR`).

## Θεωρία & Βασικές Έννοιες

- **Forward Pass**:
  $$z = X w + b, \qquad \hat{y} = \sigma(z) = \frac{1}{1 + e^{-z}}$$
- **Συνάρτηση απώλειας (MSE)**:
  $$L = \frac{1}{2N} \sum_{i=1}^{N} (\hat{y}_i - y_i)^2$$
- **Backpropagation**:
  $$\sigma'(a) = a(1-a), \qquad \frac{\partial L}{\partial z} = \frac{\hat{y}-y}{N} \odot \hat{y}(1-\hat{y}), \qquad \nabla_w L = X^T \frac{\partial L}{\partial z}$$
- **Γραμμική διαχωρισιμότητα**: ένα μοναδικό Perceptron μαθαίνει **μία ευθεία** απόφασης. Λύνει εύκολα τις πύλες `AND` και `OR`, αλλά **αποτυγχάνει στο `XOR`**.

## Ροή Εκτέλεσης

1. **Δεδομένα**: πίνακας εισόδων `X` (`4 × 2`) και διανύσματα στόχων `y_and`, `y_or`, `y_xor`.
2. **Ενεργοποίηση**: `sigmoid(z)` και `sigmoid_derivative(a)`.
3. **Κλάση `Perceptron`**: μέθοδοι `forward`, `compute_loss`, `backward`, `fit`, `predict` (κατώφλι `0.5`).
4. **Εκπαίδευση & Οπτικοποίηση**: εκπαίδευση ξεχωριστού μοντέλου για κάθε πύλη (`lr=1.0`, `epochs=2000`).

## Κύριες Υπερπαράμετροι

| Παράμετρος | Τιμή | Σημασία |
|---|---|---|
| `n_features` | `2` | Διάσταση εισόδου ($x_1, x_2$) |
| `lr` | `1.0` | Ρυθμός μάθησης (στην κλάση default `0.5`) |
| `epochs` | `2000` | Πλήθος εποχών εκπαίδευσης |
| `seed` | `42` | `np.random.seed(42)` για αναπαραγωγιμότητα |

## Τι Παράγει

- **Κονσόλα**: για κάθε πύλη (`AND`, `OR`, `XOR`), είσοδος, πραγματικός στόχος (`Target`), πιθανότητα (`Prob`) και πρόβλεψη (`Pred`).
- **Γράφημα (`2 × 3`)**: πάνω σειρά οι καμπύλες **MSE Loss**, κάτω σειρά τα **Decision Boundaries** (contour plots) για τις 3 πύλες.

## Εκτέλεση & Απαιτήσεις

```bash
pip install numpy matplotlib
python 02_Perceptron_NumPy.py
```

## Προτάσεις Πειραματισμού

- Δοκίμασε `lr=0.1` και `lr=5.0` για να δεις τη διαφορά στην ταχύτητα σύγκλισης.
- Αντικατέστησε την MSE Loss με **Binary Cross-Entropy (BCE)** και παρατήρησε πόσο απλοποιείται η παράγωγος ($\hat{y} - y$).

---

[← Προηγούμενο: 01. Lists vs NumPy vs PyTorch](01_Lists_vs_NumPy_vs_PyTorch.md) · [Ευρετήριο (README.md)](README.md) · [Επόμενο: 03. Neural Network (XOR) →](03_Neural_Network_XOR.md)
