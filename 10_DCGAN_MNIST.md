# 10. Generative Adversarial Networks — GAN (DCGAN στο MNIST)

| Πεδίο | Πληροφορία |
|---|---|
| **Ενότητα σημειώσεων** | `8` — Generative Adversarial Networks (GAN) |
| **Αρχείο κώδικα** | [10_DCGAN_MNIST.py](10_DCGAN_MNIST.py) |
| **Dataset** | `MNIST` (κανονικοποιημένο στο $[-1, 1]$ για έξοδο `Tanh`) |
| **Hardware** | Συνιστάται GPU (T4 / CUDA, ~1–1.5 λεπτό) |
| **Βιβλιοθήκες** | `torch`, `torchvision`, `numpy`, `matplotlib` |

---

## Στόχος

Υλοποίηση ενός **Deep Convolutional GAN (DCGAN)** για παραγωγή ρεαλιστικών ψηφίων MNIST από τυχαίο Γκαουσιανό θόρυβο, με το ανταγωνιστικό παιχνίδι μεταξύ **Generator ($G$)** και **Discriminator ($D$)**.

## Θεωρία & Βασικές Έννοιες

- **Ανταγωνιστική εκπαίδευση**:
  - Ο `D` προσπαθεί να ξεχωρίσει πραγματικές εικόνες (`real_labels = 0.9` — *label smoothing* για σταθερότητα) από ψεύτικες (`0.0`). Χρησιμοποιείται `.detach()` στα `fake_imgs` ώστε να μην ενημερώνεται ο `G`.
  - Ο `G` προσπαθεί να ξεγελάσει τον `D` ώστε να ταξινομήσει τις παραγόμενες εικόνες ως `1.0`.
- **DCGAN οδηγίες**: `ConvTranspose2d` στον `G`, `LeakyReLU(0.2)` στον `D`, `BatchNorm2d`, αρχικοποίηση βαρών $\mathcal{N}(0, 0.02)$ (`weights_init`) και `Adam` με `betas=(0.5, 0.999)`.
- **Σταθερός θόρυβος (`fixed_noise`)**: μας επιτρέπει να παρακολουθούμε την εξέλιξη των **ίδιων 16 ψηφίων** ανά epoch.

## Αρχιτεκτονική

- **`Generator(z_dim=100)`**: `[100,1,1]` → `ConvT(256, 7, 1, 0) + BN + ReLU` → `[256,7,7]` → `ConvT(128, 4, 2, 1) + BN + ReLU` → `[128,14,14]` → `ConvT(1, 4, 2, 1) + Tanh` → `[1,28,28]`
- **`Discriminator`**: `[1,28,28]` → `Conv(64, 4, 2, 1) + LeakyReLU(0.2)` → `Conv(128, 4, 2, 1) + BN + LeakyReLU(0.2)` → `Flatten(6272)` → `Linear(6272, 1)` (ωμό logit)

## Κύριες Υπερπαράμετροι

| Παράμετρος | Τιμή | Σημασία |
|---|---|---|
| `latent_dim` | `100` | Διάσταση τυχαίου διανύσματος θορύβου $z$ |
| `batch_size` | `128` | Μέγεθος batch (`drop_last=True`) |
| `lr` / `betas` | `2e-4` / `(0.5, 0.999)` | `Adam` για `G` και `D` |
| `criterion` | `BCEWithLogitsLoss` | Αριθμητικά σταθερό adversarial loss |
| `real_labels` | `0.9` | One-sided label smoothing |
| `epochs` | `10` | Στιγμιότυπα αποθηκεύονται στα `1, epochs//2, epochs` |

## Τι Παράγει

- **Κονσόλα**: πλήθος παραμέτρων `G`/`D`, `D Loss` και `G Loss` ανά epoch, συνολικός χρόνος.
- **Γράφημα 1**: καμπύλες `Discriminator Loss` vs `Generator Loss`.
- **Γράφημα 2 (`1 × 3`)**: πλέγματα `4 × 4` παραγόμενων ψηφίων από `fixed_noise` στα epochs 1, 5 και 10.

## Εκτέλεση & Απαιτήσεις

```bash
pip install torch torchvision numpy matplotlib
python 10_DCGAN_MNIST.py
```

## Προτάσεις Πειραματισμού

- Ανέβασε τα `epochs` σε `20–30` σε GPU για ακόμα πιο καθαρά ψηφία.
- Αφαίρεσε το label smoothing (`0.9 → 1.0`) και παρατήρησε αν αποσταθεροποιείται ο ανταγωνισμός `D` vs `G`.

---

[← Προηγούμενο: 09. Denoising Autoencoder](09_Denoising_Autoencoder_MNIST.md) · [Ευρετήριο (README.md)](README.md) · [Επόμενο: 11. Mini-SRGAN (4x Super-Resolution) →](11_Mini_SRGAN_Super_Resolution.md)
