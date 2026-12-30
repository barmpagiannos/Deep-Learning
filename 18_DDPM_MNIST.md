# 18. Diffusion Models — Απλό DDPM σε MNIST

| Πεδίο | Πληροφορία |
|---|---|
| **Ενότητα σημειώσεων** | `10` — Denoising Diffusion Probabilistic Models (DDPM) |
| **Αρχείο κώδικα** | [18_DDPM_MNIST.py](18_DDPM_MNIST.py) |
| **Dataset** | `MNIST` (κανονικοποίηση στο $[-1, 1]$) |
| **Hardware** | Συνιστάται GPU (T4 / CUDA, ~1–2 λεπτά) |
| **Βιβλιοθήκες** | `torch`, `torchvision`, `matplotlib` |

---

## Στόχος

Πρώτη πλήρης υλοποίηση ενός **DDPM (Diffusion Model)** από το μηδέν για παραγωγή ψηφίων `MNIST`: **Forward Diffusion** (κλειστού τύπου προσθήκη θορύβου `q_sample`), **TinyUNet** με **Sinusoidal Time Embedding**, εκπαίδευση πρόβλεψης θορύβου ($\varepsilon$) και **Reverse Diffusion (`sample_ddpm`)**.

## Θεωρία & Βασικές Έννοιες

- **Forward Diffusion (χωρίς loop)**:
  $$x_t = \sqrt{\bar{\alpha}_t}\, x_0 + \sqrt{1 - \bar{\alpha}_t}\, \varepsilon, \qquad \varepsilon \sim \mathcal{N}(0, I)$$
- **Στόχος εκπαίδευσης**: το U-Net προβλέπει τον θόρυβο $\varepsilon_\theta(x_t, t)$ και ελαχιστοποιούμε $\text{MSE}(\varepsilon_\theta(x_t, t), \varepsilon)$.
- **Reverse Diffusion**: ξεκινώντας από $x_{T-1} \sim \mathcal{N}(0, I)$ αφαιρούμε σταδιακά τον προβλεπόμενο θόρυβο για $t = 199 \to 0$.
- **Time Embedding**: ημιτονοειδής κωδικοποίηση (`SinusoidalPosEmb`) ώστε το ίδιο U-Net να γνωρίζει σε ποιο στάδιο θορύβου $t$ βρίσκεται.

## Αρχιτεκτονική `TinyUNet`

- **Time MLP**: `SinusoidalPosEmb(64)` → `Linear(64, 64)` → `SiLU`.
- **`ConvBlock`**: `Conv2d` + `GroupNorm(8)` + `SiLU` + προσθήκη `time_mlp(t_emb)` + `Conv2d` + `GroupNorm(8)` + `SiLU`.
- **Encoder**: `enc1 (1→32, 28×28)` → `down1` → `enc2 (32→64, 14×14)` → `down2`.
- **Bottleneck**: `mid (64→64, 7×7)`.
- **Decoder (με Skip Connections)**: `up1 + cat(e2) → dec1 (128→32)` → `up2 + cat(e1) → dec2 (64→32)` → `Conv2d(32→1, 1×1)`.

## Κύριες Υπερπαράμετροι

| Παράμετρος | Τιμή | Σημασία |
|---|---|---|
| `T` | `200` | Πλήθος βημάτων διάχυσης (πιο γρήγορο από 1000) |
| `betas` | `linspace(1e-4, 0.02, 200)` | Γραμμικό noise schedule |
| `base_ch` / `time_dim` | `32` / `64` | Κανάλια `TinyUNet` & διάσταση χρόνου |
| `batch_size` / `epochs` | `128` / `6` | `AdamW(lr=2e-4)` |
| `save_steps` | `(199, 150, 100, 50, 20, 0)` | Στιγμιότυπα reverse diffusion |

## Τι Παράγει

- **Γράφημα 1 (`1 × 6`)**: Forward Diffusion — σταδιακή καταστροφή ενός ψηφίου από `t=0` ως `t=199`.
- **Γράφημα 2**: καμπύλη Training Loss (`Noise Prediction MSE`).
- **Γράφημα 3 (`1 × 6`)**: Reverse Diffusion — σταδιακή αποθορυβοποίηση από `t=199` σε `t=0`.
- **Γράφημα 4**: πλέγμα `4 × 4` νέων ψηφίων από καθαρό θόρυβο.

## Εκτέλεση & Απαιτήσεις

```bash
pip install torch torchvision matplotlib
python 18_DDPM_MNIST.py
```

## Προτάσεις Πειραματισμού

- Ανέβασε τα `epochs` σε `12–15` σε GPU για πολύ πιο καθαρά ψηφία.
- Σύγκρινε το γραμμικό `betas` schedule με ένα **cosine schedule**.

---

[← Προηγούμενο: 17. Transformers & mini-GPT](17_Transformers_MiniGPT.md) · [Ευρετήριο (README.md)](README.md) · [Επόμενο: 19. DDPM σε Fashion-MNIST →](19_DDPM_FashionMNIST.md)
