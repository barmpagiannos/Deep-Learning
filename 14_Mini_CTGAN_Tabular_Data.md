# 14. Mini-CTGAN — Συνθετικά Δεδομένα Πινάκων (Tabular Data)

| Πεδίο | Πληροφορία |
|---|---|
| **Ενότητα σημειώσεων** | `8.4` — Εφαρμογή GAN: Tabular Synthetic Data |
| **Αρχείο κώδικα** | [14_Mini_CTGAN_Tabular_Data.py](14_Mini_CTGAN_Tabular_Data.py) |
| **Dataset** | Συνθετικός τραπεζικός πίνακας (`3.000` πελάτες, 4 αριθμητικές στήλες + `Segment`) |
| **Hardware** | CPU (τρέχει πολύ γρήγορα!) ή GPU |
| **Βιβλιοθήκες** | `numpy`, `pandas`, `torch`, `scikit-learn`, `matplotlib` |

---

## Στόχος

Παραγωγή **ανώνυμων συνθετικών γραμμών πίνακα** (3.000 πελάτες: 1.500 `Standard` + 1.500 `Premium`) με ένα **Conditional Tabular GAN (Mini-CTGAN)** που διατηρεί τις στατιστικές κατανομές, τους μέσους όρους/αποκλίσεις και τις **συσχετίσεις μεταξύ στηλών**.

## Θεωρία & Βασικές Έννοιες

- **Συνθήκη (`cond`)**: τόσο ο Generator όσο και ο Discriminator λαμβάνουν το `Segment` (`0 = Standard`, `1 = Premium`) ώστε να παράγονται ελεγχόμενα συνθετικά δεδομένα ανά κατηγορία.
- **Κανονικοποίηση**: `MinMaxScaler(feature_range=(-1, 1))` ταιριάζει απόλυτα με την έξοδο `Tanh` του Generator. Μετά την παραγωγή εφαρμόζεται `inverse_transform`.
- **Label smoothing `0.9`**: σταθεροποιεί την εκπαίδευση ώστε ο `D` να μην κυριαρχήσει υπερβολικά γρήγορα.

## Αρχιτεκτονική

- **Στήλες πίνακα**: `Age`, `Income_k`, `Credit_Score`, `Loan_k` + `Segment` (`0/1`).
- **`TabularGenerator`**: `cat([z (16), c (1)]) → 17` → `Linear(17, 64) + LeakyReLU(0.2)` → `Linear(64, 64) + LeakyReLU(0.2)` → `Linear(64, 4) + Tanh`.
- **`TabularDiscriminator`**: `cat([x (4), c (1)]) → 5` → `Linear(5, 64) + LeakyReLU(0.2) + Dropout(0.1)` → `Linear(64, 64) + LeakyReLU(0.2)` → `Linear(64, 1)`.

## Κύριες Υπερπαράμετροι

| Παράμετρος | Τιμή | Σημασία |
|---|---|---|
| `n_per_segment` | `1500` | Δείγματα ανά κατηγορία (σύνολο `3000`) |
| `noise_dim` | `16` | Διάσταση θορύβου `z` |
| `batch_size` | `64` | Μέγεθος batch (`drop_last=True`) |
| `lr` / `betas` | `2e-4` / `(0.5, 0.999)` | `Adam` για `G` και `D` |
| `epochs` | `120` | Εποχές εκπαίδευσης |

## Τι Παράγει

- **Κονσόλα**: δείγμα 5 πραγματικών & 5 συνθετικών πελατών, πίνακας σύγκρισης `Real_Mean / Synth_Mean / Real_Std / Synth_Std`.
- **Γράφημα 1 (`1 × 4`)**: ιστογράμματα κατανομών `Real` vs `Synthetic` για κάθε στήλη.
- **Γράφημα 2 (`1 × 2`)**: heatmaps **Correlation Matrices** (Real vs Synthetic).
- **Γράφημα 3 (`1 × 2`)**: 2D Scatter plots `Income_k` vs `Loan_k` ανά `Segment`.

## Εκτέλεση & Απαιτήσεις

```bash
pip install numpy pandas torch scikit-learn matplotlib
python 14_Mini_CTGAN_Tabular_Data.py
```

## Προτάσεις Πειραματισμού

- Εκπαίδευσε έναν classifier πρόβλεψης `Segment` στα συνθετικά δεδομένα και δοκίμασέ τον στα πραγματικά (TSTR — Train on Synthetic, Test on Real).
- Αύξησε τα `epochs` σε `250` και δες πόσο πλησιάζουν ακόμα περισσότερο οι πίνακες συσχέτισης.

---

[← Προηγούμενο: 13. Mini-GANomaly (Ανίχνευση Ανωμαλιών)](13_Mini_GANomaly_Anomaly_Detection.md) · [Ευρετήριο (README.md)](README.md) · [Επόμενο: 15. Mini-VAE-GAN →](15_Mini_VAE_GAN.md)
