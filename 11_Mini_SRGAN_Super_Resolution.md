# 11. Mini-SRGAN — Αύξηση Ανάλυσης 4× σε Πραγματικό Χρόνο

| Πεδίο | Πληροφορία |
|---|---|
| **Ενότητα σημειώσεων** | `8.1` — Εφαρμογή GAN: Super-Resolution |
| **Αρχείο κώδικα** | [11_Mini_SRGAN_Super_Resolution.py](11_Mini_SRGAN_Super_Resolution.py) |
| **Dataset** | `Fashion-MNIST` (`28×28` → υποβάθμιση bicubic σε `7×7`, κανονικοποίηση `[-1, 1]`) |
| **Hardware** | Συνιστάται GPU (αυτόματη προσαρμογή σε CPU: 6.000 δείγματα, 4 epochs) |
| **Βιβλιοθήκες** | `torch`, `torchvision`, `matplotlib` |

---

## Στόχος

Υπερανάλυση εικόνων **4×** (`7×7 → 28×28`) σε **ένα μόνο forward pass** με μια απλοποιημένη έκδοση του **SRGAN** (`MiniSRGenerator` με `ResBlock` & `PixelShuffle(2)` + `MiniSRDiscriminator`), συγκρινόμενη με το κλασικό **Bicubic interpolation**.

## Θεωρία & Βασικές Έννοιες

- **`PixelShuffle(2)` (Sub-pixel convolution)**: αναδιατάσσει $4 \cdot C$ κανάλια σε διπλάσιο ύψος και πλάτος (`7→14→28`), αποφεύγοντας τα checkerboard artifacts των `ConvTranspose2d`.
- **Skip connections (`ResBlock`)**: βοηθούν τη ροή πληροφορίας χαμηλής συχνότητας και των κλίσεων.
- **Υβριδικό Loss Generator**:
  $$\mathcal{L}_G = \mathcal{L}_{1}(\hat{x}, x) + \lambda_{\text{adv}} \mathcal{L}_{\text{BCE}}(D(\hat{x}), 1)$$
  με μικρό $\lambda_{\text{adv}} = 0.005$ ώστε να προστεθεί ευκρίνεια χωρίς να παραμορφώνεται το σχήμα.

## Αρχιτεκτονική

- **`MiniSRGenerator(ch=64)`**: `head (1→64, PReLU)` → `2 × ResBlock(64)` (με global skip) → `2 × (Conv2d(64→256) + PixelShuffle(2) + PReLU)` → `Conv2d(64→1) + Tanh`.
- **`MiniSRDiscriminator`**: 3 στρώματα `Conv2d` (`stride=2`, `32→64→128`, `BatchNorm2d`, `LeakyReLU(0.2)`) → `AdaptiveAvgPool2d(1)` → `Linear(128, 1)`.

## Κύριες Υπερπαράμετροι

| Παράμετρος | Τιμή | Σημασία |
|---|---|---|
| `epochs` | `8` (GPU) / `4` (CPU) | Αυτόματη προσαρμογή ανά συσκευή |
| `batch_size` | `128` | `drop_last=True` (CPU: 6.000 δείγματα) |
| `lr` / `betas` | `2e-4` / `(0.5, 0.999)` | Ξεχωριστός `Adam` για `G` και `D` |
| `lambda_adv` | `0.005` | Βάρος adversarial loss |
| `ch` | `64` | Βασικός αριθμός καναλιών Generator |

## Τι Παράγει

- **Κονσόλα**: παράμετροι `G`/`D`, `D Loss` & `G Loss` ανά epoch, χρόνος εκπαίδευσης και **ταχύτητα inference (ms / εικόνα)**.
- **Γράφημα (`5 × 4`)**: 5 εικόνες test σε 4 στήλες: `Low-Res (7×7)` | `Bicubic (28×28)` | `Mini-SRGAN (28×28)` | `Original HR (28×28)`.

## Εκτέλεση & Απαιτήσεις

```bash
pip install torch torchvision matplotlib
python 11_Mini_SRGAN_Super_Resolution.py
```

## Προτάσεις Πειραματισμού

- Δοκίμασε `lambda_adv = 0.0` (καθαρό L1) vs `0.05` για να δεις τη διαφορά ανάμεσα σε ομαλό και πιο έντονο/θόρυβώδες αποτέλεσμα.
- Πρόσθεσε υπολογισμό **PSNR / SSIM** μεταξύ Bicubic και Mini-SRGAN.

---

[← Προηγούμενο: 10. DCGAN στο MNIST](10_DCGAN_MNIST.md) · [Ευρετήριο (README.md)](README.md) · [Επόμενο: 12. Mini-Pix2Pix (Σκίτσο → Εικόνα) →](12_Mini_Pix2Pix_Sketch_to_Image.md)
