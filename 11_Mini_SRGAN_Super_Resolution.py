# -*- coding: utf-8 -*-
"""
11. Αύξηση Ανάλυσης 4x σε Πραγματικό Χρόνο (Mini-SRGAN)
Ενότητα σημειώσεων: 8.1

Mini-SRGAN με Residual Blocks και PixelShuffle για 4x Super-Resolution (7x7 -> 28x28) στο Fashion-MNIST.
Πηγή: [] Deep Learning.ipynb ([]_deep_learning.py)
"""

# ==============================================================================
# 1. Εισαγωγές & έλεγχος συσκευής (συνιστάται T4 GPU)
# ==============================================================================
import time
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms
import matplotlib.pyplot as plt

torch.manual_seed(42)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Active device:", device)
if device.type == "cuda":
    print("GPU:", torch.cuda.get_device_name(0))


# ==============================================================================
# 2. Φόρτωση Fashion-MNIST ([-1, 1]) & επιλογή μεγέθους ανάλογα με GPU/CPU
# ==============================================================================
transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.5,), (0.5,))  # [0, 1] -> [-1, 1] για Tanh έξοδο
])

train_full = datasets.FashionMNIST(root="./data", train=True, download=True, transform=transform)
test_ds = datasets.FashionMNIST(root="./data", train=False, download=True, transform=transform)

# Αν τρέχεις σε CPU, κρατάμε μικρότερο υποσύνολο για να μην περιμένεις πολύ
if device.type == "cuda":
    train_ds = train_full
    epochs = 8
else:
    print("Προσοχή: Τρέχεις σε CPU — χρησιμοποιώ 6.000 δείγματα & 4 epochs για ταχύτητα.")
    train_ds = Subset(train_full, range(6000))
    epochs = 4

train_loader = DataLoader(train_ds, batch_size=128, shuffle=True, drop_last=True)
test_loader = DataLoader(test_ds, batch_size=16, shuffle=True)


def make_low_res(hr_imgs):
    """Υποβαθμίζει εικόνες 28x28 σε 7x7 (4x downsampling)."""
    return F.interpolate(hr_imgs, size=(7, 7), mode="bicubic", align_corners=False).clamp(-1, 1)


# ==============================================================================
# 3. Αρχιτεκτονική Mini-SRGAN (Generator με PixelShuffle + CNN Discriminator)
# ==============================================================================
class ResBlock(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(channels),
            nn.PReLU(),
            nn.Conv2d(channels, channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(channels),
        )

    def forward(self, x):
        return x + self.block(x)  # Skip connection


class MiniSRGenerator(nn.Module):
    """Παίρνει θολή εικόνα (1, 7, 7) και βγάζει καθαρή (1, 28, 28)."""
    def __init__(self, ch=64):
        super().__init__()
        self.head = nn.Sequential(
            nn.Conv2d(1, ch, kernel_size=3, padding=1),
            nn.PReLU()
        )
        self.res_blocks = nn.Sequential(
            ResBlock(ch),
            ResBlock(ch)
        )
        # 2 στάδια 2x upscaling με PixelShuffle: 7x7 -> 14x14 -> 28x28
        self.upsample = nn.Sequential(
            nn.Conv2d(ch, ch * 4, kernel_size=3, padding=1),
            nn.PixelShuffle(2),
            nn.PReLU(),
            nn.Conv2d(ch, ch * 4, kernel_size=3, padding=1),
            nn.PixelShuffle(2),
            nn.PReLU(),
        )
        self.tail = nn.Sequential(
            nn.Conv2d(ch, 1, kernel_size=3, padding=1),
            nn.Tanh()  # Τιμές στο [-1, 1]
        )

    def forward(self, x):
        h = self.head(x)
        h = h + self.res_blocks(h)
        h = self.upsample(h)
        return self.tail(h)


class MiniSRDiscriminator(nn.Module):
    """Κρίνει αν μια εικόνα 28x28 είναι πραγματική (Real) ή από τον Generator (Fake)."""
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, stride=2, padding=1),   # 28x28 -> 14x14
            nn.LeakyReLU(0.2, inplace=True),

            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),  # 14x14 -> 7x7
            nn.BatchNorm2d(64),
            nn.LeakyReLU(0.2, inplace=True),

            nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=1), # 7x7 -> 4x4
            nn.BatchNorm2d(128),
            nn.LeakyReLU(0.2, inplace=True),

            nn.AdaptiveAvgPool2d(1),                                # -> (B, 128, 1, 1)
            nn.Flatten(),
            nn.Linear(128, 1)                                       # 1 logit για BCEWithLogitsLoss
        )

    def forward(self, x):
        return self.net(x)


G = MiniSRGenerator(ch=64).to(device)
D = MiniSRDiscriminator().to(device)

print(f"Generator παράμετροι:     {sum(p.numel() for p in G.parameters()):,}")
print(f"Discriminator παράμετροι: {sum(p.numel() for p in D.parameters()):,}")


# ==============================================================================
# 4. Loss Functions & Optimizers (ξεχωριστός Adam για G και D)
# ==============================================================================
bce_loss = nn.BCEWithLogitsLoss()
l1_loss = nn.L1Loss()

# Στα GANs το betas=(0.5, 0.999) σταθεροποιεί την εκπαίδευση
opt_G = torch.optim.Adam(G.parameters(), lr=2e-4, betas=(0.5, 0.999))
opt_D = torch.optim.Adam(D.parameters(), lr=2e-4, betas=(0.5, 0.999))

lambda_adv = 0.005  # Βάρος του adversarial loss (μικρό για να μη χαλάει το σχήμα)

g_losses, d_losses = [], []
t0 = time.perf_counter()
print("-" * 65)


# ==============================================================================
# 5. Βρόχος Εκπαίδευσης GAN (εναλλάξ εκπαίδευση D και G)
# ==============================================================================
for epoch in range(1, epochs + 1):
    G.train()
    D.train()
    run_g, run_d = 0.0, 0.0

    for hr_imgs, _ in train_loader:
        hr_imgs = hr_imgs.to(device)
        lr_imgs = make_low_res(hr_imgs)

        # ----- (Α) Εκπαίδευση Discriminator -----
        fake_hr = G(lr_imgs)

        pred_real = D(hr_imgs)
        pred_fake = D(fake_hr.detach())  # .detach() -> δεν ενημερώνουμε τον G εδώ

        loss_d_real = bce_loss(pred_real, torch.ones_like(pred_real))
        loss_d_fake = bce_loss(pred_fake, torch.zeros_like(pred_fake))
        loss_D = 0.5 * (loss_d_real + loss_d_fake)

        opt_D.zero_grad()
        loss_D.backward()
        opt_D.step()

        # ----- (Β) Εκπαίδευση Generator -----
        pred_fake_for_g = D(fake_hr)
        loss_content = l1_loss(fake_hr, hr_imgs)                              # Πιστότητα pixels
        loss_adv = bce_loss(pred_fake_for_g, torch.ones_like(pred_fake_for_g)) # Ξεγέλασμα του D
        loss_G = loss_content + lambda_adv * loss_adv

        opt_G.zero_grad()
        loss_G.backward()
        opt_G.step()

        run_g += loss_G.item()
        run_d += loss_D.item()

    avg_g = run_g / len(train_loader)
    avg_d = run_d / len(train_loader)
    g_losses.append(avg_g)
    d_losses.append(avg_d)
    print(f"Epoch {epoch:2d}/{epochs} | D Loss: {avg_d:.4f} | G Loss: {avg_g:.4f}")

print(f"\nΧρόνος εκπαίδευσης: {time.perf_counter() - t0:.1f} s")


# ==============================================================================
# 6. Αξιολόγηση & Μέτρηση Ταχύτητας σε Πραγματικό Χρόνο (1 Forward Pass)
# ==============================================================================
G.eval()
hr_batch, _ = next(iter(test_loader))
hr_batch = hr_batch[:5].to(device)
lr_batch = make_low_res(hr_batch)

# Κλασικό Bicubic upscaling (χωρίς AI) για σύγκριση
bicubic_batch = F.interpolate(lr_batch, size=(28, 28), mode="bicubic", align_corners=False).clamp(-1, 1)

# Μέτρηση χρόνου inference του Mini-SRGAN
with torch.no_grad():
    _ = G(lr_batch)  # warm-up
    if device.type == "cuda":
        torch.cuda.synchronize()
    t_inf = time.perf_counter()
    sr_batch = G(lr_batch)
    if device.type == "cuda":
        torch.cuda.synchronize()
    ms_per_img = (time.perf_counter() - t_inf) * 1000 / hr_batch.size(0)

print(f"Ταχύτητα Mini-SRGAN ({device}): {ms_per_img:.2f} ms / εικόνα (1 μόνο forward pass!)")


# ==============================================================================
# 7. Οπτική Σύγκριση: Low-Res (7x7) | Bicubic | Mini-SRGAN | Original HR (28x28)
# ==============================================================================
def to_img(t):
    return (t.squeeze().cpu().numpy() * 0.5 + 0.5).clip(0, 1)

fig, axes = plt.subplots(5, 4, figsize=(8.5, 10))
titles = ["Low-Res (7×7)", "Bicubic (28×28)", "Mini-SRGAN (28×28)", "Original HR (28×28)"]

for row in range(5):
    imgs_row = [lr_batch[row], bicubic_batch[row], sr_batch[row], hr_batch[row]]
    for col, img_t in enumerate(imgs_row):
        axes[row, col].imshow(to_img(img_t), cmap="gray")
        if row == 0:
            axes[row, col].set_title(titles[col], fontsize=10, fontweight="bold")
        axes[row, col].axis("off")

plt.suptitle("4x Super-Resolution με Mini-SRGAN", fontsize=13, y=0.99)
plt.tight_layout()
plt.show()
