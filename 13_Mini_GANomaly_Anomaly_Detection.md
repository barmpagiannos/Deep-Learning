# 13. Mini-GANomaly — Ανίχνευση Ανωμαλιών με GAN

| Πεδίο | Πληροφορία |
|---|---|
| **Ενότητα σημειώσεων** | `8.3` — Εφαρμογή GAN: One-Class Anomaly Detection |
| **Αρχείο κώδικα** | [13_Mini_GANomaly_Anomaly_Detection.py](13_Mini_GANomaly_Anomaly_Detection.py) |
| **Dataset** | `Fashion-MNIST` (εκπαίδευση **μόνο** σε `Sneaker`, κλάση `7`) |
| **Hardware** | GPU ή CPU (`15` epochs σε GPU / `8` σε CPU) |
| **Βιβλιοθήκες** | `torch`, `torchvision`, `numpy`, `scikit-learn`, `matplotlib` |

---

## Στόχος

Εκπαίδευση ενός συστήματος **ανίχνευσης ανωμαλιών** (Mini-GANomaly) **αποκλειστικά σε κανονικά δείγματα** (`6.000` Sneakers), ώστε να εντοπίζει τόσο **ξένα αντικείμενα** (άλλες κλάσεις Fashion-MNIST) όσο και **τοπικά ελαττώματα** (τεχνητή κηλίδα `7×7`) μέσω **Anomaly Score**, **ROC-AUC** και **χαρτών σφάλματος (Heatmaps)**.

## Θεωρία & Βασικές Έννοιες

- **Αρχιτεκτονική Encoder–Decoder–Encoder**: `x → enc1 → z → dec → x̂ → enc2 → ẑ`.
- **Τριπλό Loss Generator**:
  $$\mathcal{L}_G = 50 \, \underbrace{\|x - \hat{x}\|_1}_{\mathcal{L}_{\text{con}}} + 1.0 \, \underbrace{\|z - \hat{z}\|_2^2}_{\mathcal{L}_{\text{enc}}} + 1.0 \, \underbrace{\|f(x) - f(\hat{x})\|_2^2}_{\mathcal{L}_{\text{adv (feature matching)}}}$$
- **Anomaly Score**: `rec_err + 0.1 * lat_err`, με κατώφλι το **95ο εκατοστημόριο** των κανονικών δειγμάτων.
- **ROC-AUC**: ποσοτική μετρική διαχωρισμού (`1.0` = τέλειος διαχωρισμός κανονικών vs ανωμαλιών).

## Αρχιτεκτονική

- **`Encoder(latent_dim=32)`**: `Conv(32, 14×14)` → `Conv(64, 7×7)` → `Flatten` → `Linear(64×7×7, 32)`.
- **`Decoder(latent_dim=32)`**: `Linear(32, 64×7×7)` → `Unflatten` → `ConvT(32, 14×14)` → `ConvT(1, 28×28) + Tanh`.
- **`FeatureDiscriminator`**: επιστρέφει `(logit, feat)` με `feat` μεγέθους `128` από `AdaptiveAvgPool2d(1)`.

## Κύριες Υπερπαράμετροι

| Παράμετρος | Τιμή | Σημασία |
|---|---|---|
| `NORMAL_CLASS` | `7` (`Sneaker`) | Η μοναδική «κανονική» κλάση εκπαίδευσης |
| `latent_dim` | `32` | Διάσταση λανθάνοντος διανύσματος `z` |
| `epochs` | `15` (GPU) / `8` (CPU) | Εποχές εκπαίδευσης |
| `lr` / `betas` | `5e-4` / `(0.5, 0.999)` | `Adam` για `G` και `D` |
| `weights` | `50.0 / 1.0 / 1.0` | Βάρη `L_con / L_enc / L_adv` |
| `threshold` | `95th percentile` | Κατώφλι κανονικών scores |

## Τι Παράγει

- **Κονσόλα**: μέσα Anomaly Scores (κανονικά vs ανωμαλίες) και **ROC-AUC Score**.
- **Γράφημα 1**: ιστόγραμμα κατανομών Anomaly Score (πράσινο Sneakers vs κόκκινο άλλες κλάσεις) + διακεκομμένη γραμμή κατωφλιού.
- **Γράφημα 2 (`6 × 3`)**: `Είσοδος (x)` | `Ανακατασκευή (x̂)` | `Χάρτης Σφάλματος |x - x̂|` (`cmap="hot"`) για 2 κανονικά, 2 ελαττωματικά Sneakers και 2 ξένα αντικείμενα.

## Εκτέλεση & Απαιτήσεις

```bash
pip install torch torchvision numpy scikit-learn matplotlib
python 13_Mini_GANomaly_Anomaly_Detection.py
```

## Προτάσεις Πειραματισμού

- Άλλαξε το `NORMAL_CLASS` σε `8` (`Bag`) ή `1` (`Trouser`) και σύγκρινε το `ROC-AUC`.
- Δοκίμασε διαφορετικό μέγεθος/ένταση ελαττώματος στην `add_defect()` και δες πώς αλλάζει ο χάρτης σφάλματος.

---

[← Προηγούμενο: 12. Mini-Pix2Pix (Σκίτσο → Εικόνα)](12_Mini_Pix2Pix_Sketch_to_Image.md) · [Ευρετήριο (README.md)](README.md) · [Επόμενο: 14. Mini-CTGAN (Συνθετικά Δεδομένα Πινάκων) →](14_Mini_CTGAN_Tabular_Data.md)
