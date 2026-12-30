# 15. Mini-VAE-GAN — VAE Decoder με GAN Loss

| Πεδίο | Πληροφορία |
|---|---|
| **Ενότητα σημειώσεων** | `8.5` — Υβριδικό Παραγωγικό Μοντέλο (VAE + GAN) |
| **Αρχείο κώδικα** | [15_Mini_VAE_GAN.py](15_Mini_VAE_GAN.py) |
| **Dataset** | `Fashion-MNIST` (κανονικοποίηση στο $[-1, 1]$) |
| **Hardware** | Συνιστάται GPU (`10` epochs GPU / `8.000` δείγματα & `5` epochs CPU) |
| **Βιβλιοθήκες** | `torch`, `torchvision`, `matplotlib` |

---

## Στόχος

Πειραματική σύγκριση ανάμεσα σε:
1. Ένα **Απλό Convolutional VAE** (`MSE + β·KL`), το οποίο παράγει ομαλές αλλά συχνά **θολές** εικόνες, και
2. Ένα **Mini-VAE-GAN** (`L1 + β·KL + λ·PatchGAN Loss`), που προσθέτει **Adversarial Loss** στον Decoder (παρόμοια ιδέα με τον VAE Decoder του Stable Diffusion) για **πιο κοφτερές ακμές**.

## Θεωρία & Βασικές Έννοιες

- **Reparameterization Trick**: $z = \mu + \sigma \odot \varepsilon$, με $\sigma = \exp(0.5 \log \sigma^2)$ και $\varepsilon \sim \mathcal{N}(0, I)$, ώστε τα gradients να διαδίδονται στον Encoder.
- **KL Divergence**: διατηρεί τον λανθάνοντα χώρο κοντά στην $\mathcal{N}(0, I)$ ώστε να μπορούμε να παράγουμε **νέες εικόνες** από τυχαίο $z$.
- **Μέτρηση Οξύτητας (`sharpness_score`)**: υπολογίζει το μέσο μέγεθος κλίσης (απόλυτη διαφορά γειτονικών pixels σε `x` και `y`).

## Αρχιτεκτονική

- **`ConvVAE(latent_dim=16)`**:
  - Encoder: `Conv(32, 14×14)` → `Conv(64, 7×7)` → `Flatten` → `fc_mu(16)` & `fc_logvar(16)`.
  - Decoder: `Linear(16, 64×7×7)` → `Unflatten` → `ConvT(32, 14×14)` → `ConvT(1, 28×28) + Tanh`.
- **`PatchDiscriminator`**: `32 (14×14)` → `64 (7×7)` → `128 (7×7)` → `1 (7×7)`.

## Κύριες Υπερπαράμετροι

| Παράμετρος | Τιμή | Σημασία |
|---|---|---|
| `LATENT_DIM` | `16` | Διάσταση λανθάνοντος χώρου |
| `BETA_KL` | `0.005` | Βάρος όρου KL divergence |
| `LAMBDA_ADV` | `0.02` | Βάρος PatchGAN adversarial loss |
| `epochs` | `10` (GPU) / `5` (CPU) | Εποχές για κάθε ένα από τα 2 μοντέλα |
| `opt_plain` / `opt_vg` / `opt_D` | `Adam(1e-3)` / `Adam(1e-3, β1=0.5)` / `Adam(2e-4, β1=0.5)` | Optimizers |

## Τι Παράγει

- **Κονσόλα**: πρόοδος εκπαίδευσης και των 2 μοντέλων και μέτρηση **Οξύτητας Ακμών** για Original, Απλό VAE και VAE-GAN.
- **Γράφημα 1 (`3 × 6`)**: ανακατασκευές 6 εικόνων test (`Original` | `Απλό VAE` | `VAE-GAN`).
- **Γράφημα 2 (`2 × 6`)**: εντελώς νέες εικόνες από τυχαίο $z \sim \mathcal{N}(0, 1)$ (`Απλό VAE Decoder` vs `VAE-GAN Decoder`).

## Εκτέλεση & Απαιτήσεις

```bash
pip install torch torchvision matplotlib
python 15_Mini_VAE_GAN.py
```

## Προτάσεις Πειραματισμού

- Δοκίμασε `LAMBDA_ADV = 0.05` και δες πώς αυξάνεται το sharpness score σε σχέση με τη δομική πιστότητα.
- Άλλαξε το `LATENT_DIM` σε `32` για ακόμα καλύτερη λεπτομέρεια στις ανακατασκευές.

---

[← Προηγούμενο: 14. Mini-CTGAN (Συνθετικά Δεδομένα Πινάκων)](14_Mini_CTGAN_Tabular_Data.md) · [Ευρετήριο (README.md)](README.md) · [Επόμενο: 16. GAN Live Evolution →](16_GAN_Live_Evolution.md)
