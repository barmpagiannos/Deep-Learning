# 09. Autoencoders (Συμπίεση & Denoising στο MNIST)

| Πεδίο | Πληροφορία |
|---|---|
| **Ενότητα σημειώσεων** | `7` — Μάθηση Χωρίς Επίβλεψη & Latent Space |
| **Αρχείο κώδικα** | [09_Denoising_Autoencoder_MNIST.py](09_Denoising_Autoencoder_MNIST.py) |
| **Dataset** | `MNIST` (τιμές pixel στο $[0, 1]$, χωρίς χρήση labels στην εκπαίδευση!) |
| **Hardware** | CPU / GPU (κατεβάζει αυτόματα το MNIST στο `./data`) |
| **Βιβλιοθήκες** | `torch`, `torchvision`, `numpy`, `matplotlib` |

---

## Στόχος

Εκπαίδευση ενός **Denoising Autoencoder** (Encoder → Bottleneck / Latent Space → Decoder) που μαθαίνει να **συμπιέζει** εικόνες `784` pixels σε μόλις `32` αριθμούς (**24.5× συμπίεση**), να **αφαιρεί Γκαουσιανό θόρυβο** και να επιτρέπει ομαλή **παρεμβολή (interpolation)** μεταξύ δύο ψηφίων.

## Θεωρία & Βασικές Έννοιες

- **Αυτο-επιβλεπόμενη / μη επιβλεπόμενη μάθηση**: δεν χρησιμοποιούνται labels. Είσοδος είναι η θορυβώδης εικόνα `x + ε`, στόχος η καθαρή `x`.
- **Bottleneck (Latent Space)**: αναγκάζει το δίκτυο να διατηρήσει την ουσιαστική δομή του ψηφίου και να αγνοήσει τον θόρυβο.
- **Γραμμική παρεμβολή**: $z(\alpha) = (1 - \alpha) z_A + \alpha z_B$ για $\alpha \in [0, 1]$ παράγει ενδιάμεσες μορφές στον λανθάνοντα χώρο.

## Αρχιτεκτονική `DenoisingAutoencoder`

- **Encoder**: `Flatten (784)` → `Linear(784, 256) + ReLU` → `Linear(256, 64) + ReLU` → `Linear(64, 32)`
- **Decoder**: `Linear(32, 64) + ReLU` → `Linear(64, 256) + ReLU` → `Linear(256, 784) + Sigmoid` → `view(-1, 1, 28, 28)`
- **`add_noise()`**: προσθέτει `noise_factor * randn_like(images)` και κάνει `clamp(0.0, 1.0)`.

## Κύριες Υπερπαράμετροι

| Παράμετρος | Τιμή | Σημασία |
|---|---|---|
| `latent_dim` | `32` | Διάσταση bottleneck (`784/32 = 24.5×` συμπίεση) |
| `noise_factor` | `0.35` | Ένταση Γκαουσιανού θορύβου εισόδου |
| `batch_size` | `128` | Μέγεθος mini-batch |
| `criterion` / `optimizer` | `MSELoss` / `Adam(1e-3)` | Σφάλμα ανακατασκευής & βελτιστοποιητής |
| `epochs` | `10` | Πλήθος εποχών |

## Τι Παράγει

- **Κονσόλα**: λόγος συμπίεσης, πλήθος παραμέτρων, Train/Test MSE ανά epoch και χρόνος.
- **Γράφημα 1**: καμπύλες Reconstruction Loss (MSE).
- **Γράφημα 2 (`3 × 8`)**: Original vs Noisy vs Denoised ψηφία από το test set.
- **Γράφημα 3 (`1 × 8`)**: παρεμβολή (interpolation) στον Latent Space από το 1ο στο 2ο ψηφίο ($\alpha = 0.00 \to 1.00$).

## Εκτέλεση & Απαιτήσεις

```bash
pip install torch torchvision numpy matplotlib
python 09_Denoising_Autoencoder_MNIST.py
```

## Προτάσεις Πειραματισμού

- Μείωσε το `latent_dim` σε `8` ή `2` (ώστε να σχεδιάσεις τα latent σημεία σε 2D scatter plot χρωματισμένα ανά κλάση!).
- Ανέβασε το `noise_factor` σε `0.6` για να δεις πόσο ανθεκτική είναι η αποθορυβοποίηση.

---

[← Προηγούμενο: 08. GRU vs LSTM](08_GRU_vs_LSTM.md) · [Ευρετήριο (README.md)](README.md) · [Επόμενο: 10. DCGAN στο MNIST →](10_DCGAN_MNIST.md)
