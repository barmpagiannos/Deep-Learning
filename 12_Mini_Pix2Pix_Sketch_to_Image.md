# 12. Mini-Pix2Pix — Μετατροπή Εικόνας σε Εικόνα (Σκίτσο → Πλήρης Εικόνα)

| Πεδίο | Πληροφορία |
|---|---|
| **Ενότητα σημειώσεων** | `8.2` — Εφαρμογή GAN: Conditional Image-to-Image Translation |
| **Αρχείο κώδικα** | [12_Mini_Pix2Pix_Sketch_to_Image.py](12_Mini_Pix2Pix_Sketch_to_Image.py) |
| **Dataset** | `Fashion-MNIST` + αυτόματα περιγράμματα `Sobel` (`make_sketch`) |
| **Hardware** | Συνιστάται GPU (αυτόματη προσαρμογή σε CPU: 6.000 δείγματα, 4 epochs) |
| **Βιβλιοθήκες** | `torch`, `torchvision`, `matplotlib` |

---

## Στόχος

Υλοποίηση ενός **Mini-Pix2Pix** που μετατρέπει ασπρόμαυρα σκίτσα περιγραμμάτων (εξαγόμενα αυτόματα με φίλτρα **Sobel**) σε πλήρεις εικόνες `Fashion-MNIST`, συνδυάζοντας **U-Net Generator** (με skip connections) και **Conditional PatchGAN Discriminator**.

## Θεωρία & Βασικές Έννοιες

- **Εξαγωγή σκίτσου (`make_sketch`)**: υπολογίζει μέτρο κλίσης Sobel $\sqrt{g_x^2 + g_y^2}$, κανονικοποιεί ανά εικόνα και κατωφλιώνει στο `0.25`.
- **U-Net Skip Connections**: περνούν τις ακριβείς γραμμές του σκίτσου από τον Encoder κατευθείαν στον Decoder (`torch.cat`), διατηρώντας ευθυγραμμισμένη γεωμετρία.
- **PatchGAN (`7×7`)**: αντί για έναν μόνο αριθμό Real/Fake, κρίνει ένα πλέγμα `7×7` τοπικών patches στο ζευγάρι `[σκίτσο, εικόνα]`.
- **Pix2Pix Loss**: $\mathcal{L}_G = \mathcal{L}_{\text{adv}} + \lambda_{L1} \mathcal{L}_{1}(\hat{x}, x)$ με $\lambda_{L1} = 50.0$.

## Αρχιτεκτονική

- **`MiniUNetGenerator`**:
  - Encoder: `enc1 (1→32, 14×14)` → `enc2 (32→64, 7×7)`
  - Bottleneck: `64→128` (`7×7`)
  - Decoder: `dec1 (128+64→64, 14×14)` → `dec2 (64+32→32, 28×28)` → `Conv2d(32→1) + Tanh`
- **`PatchGANDiscriminator`**: δέχεται `2` κανάλια (`cat([sketch, img])`) → `32 (14×14)` → `64 (7×7)` → `128 (7×7)` → `1 (7×7 logits)`.

## Κύριες Υπερπαράμετροι

| Παράμετρος | Τιμή | Σημασία |
|---|---|---|
| `epochs` | `8` (GPU) / `4` (CPU) | Εποχές εκπαίδευσης |
| `batch_size` | `128` | `drop_last=True` |
| `lr` / `betas` | `2e-4` / `(0.5, 0.999)` | `Adam` για `G` και `D` |
| `lambda_l1` | `50.0` | Ισορροπία πιστότητας δομής vs ρεαλιστικών υφών |
| `edge threshold` | `0.25` | Κατώφλι κανονικοποιημένου Sobel |

## Τι Παράγει

- **Κονσόλα**: πλήθος παραμέτρων `G`/`D`, losses ανά epoch, χρόνος εκπαίδευσης και **ταχύτητα inference (ms / εικόνα)**.
- **Γράφημα (`5 × 3`)**: `Είσοδος: Σκίτσο (Edges)` | `Mini-Pix2Pix (Παραγωγή)` | `Πραγματική Εικόνα (Στόχος)` για 5 άγνωστα δείγματα test.

## Εκτέλεση & Απαιτήσεις

```bash
pip install torch torchvision matplotlib
python 12_Mini_Pix2Pix_Sketch_to_Image.py
```

## Προτάσεις Πειραματισμού

- Δοκίμασε `lambda_l1 = 0` (μόνο PatchGAN loss) vs `100.0` για να δεις τον ρόλο κάθε όρου.
- Άλλαξε το κατώφλι Sobel (`0.25 → 0.40`) για πιο αραιά σκίτσα.

---

[← Προηγούμενο: 11. Mini-SRGAN (4x Super-Resolution)](11_Mini_SRGAN_Super_Resolution.md) · [Ευρετήριο (README.md)](README.md) · [Επόμενο: 13. Mini-GANomaly (Ανίχνευση Ανωμαλιών) →](13_Mini_GANomaly_Anomaly_Detection.md)
