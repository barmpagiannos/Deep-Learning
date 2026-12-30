# -*- coding: utf-8 -*-
"""
12. Μετατροπή Εικόνας σε Εικόνα (Mini-Pix2Pix — Σκίτσο → Πλήρης Εικόνα)
Ενότητα σημειώσεων: 8.2

Mini-Pix2Pix με U-Net Generator και PatchGAN Discriminator για μετατροπή σκίτσων Sobel σε πλήρεις εικόνες Fashion-MNIST.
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
# 2. Φόρτωση Fashion-MNIST ([-1, 1]) & αυτόματη δημιουργία σκίτσων (Sobel edges)
# ==============================================================================
transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.5,), (0.5,))  # [0, 1] -> [-1, 1]
])

train_full = datasets.FashionMNIST(root="./data", train=True, download=True, transform=transform)
test_ds = datasets.FashionMNIST(root="./data", train=False, download=True, transform=transform)

if device.type == "cuda":
    train_ds = train_full
    epochs = 8
else:
    print("Προσοχή: Τρέχεις σε CPU — χρησιμοποιώ 6.000 δείγματα & 4 epochs για ταχύτητα.")
    train_ds = Subset(train_full, range(6000))
    epochs = 4

train_loader = DataLoader(train_ds, batch_size=128, shuffle=True, drop_last=True)
test_loader = DataLoader(test_ds, batch_size=16, shuffle=True)

# Φίλτρα Sobel για εξαγωγή περιγραμμάτων (σκίτσου) απευθείας σε GPU/CPU
sobel_x = torch.tensor([[-1., 0., 1.],
                        [-2., 0., 2.],
                        [-1., 0., 1.]], device=device).view(1, 1, 3, 3)
sobel_y = torch.tensor([[-1., -2., -1.],
                        [ 0.,  0.,  0.],
                        [ 1.,  2.,  1.]], device=device).view(1, 1, 3, 3)

def make_sketch(real_imgs):
    """Μετατρέπει την εικόνα [-1, 1] σε καθαρό ασπρόμαυρο σκίτσο (περίγραμμα) στο [-1, 1]."""
    imgs_01 = (real_imgs + 1.0) * 0.5
    gx = F.conv2d(imgs_01, sobel_x, padding=1)
    gy = F.conv2d(imgs_01, sobel_y, padding=1)
    mag = torch.sqrt(gx ** 2 + gy ** 2 + 1e-6)

    # Κανονικοποίηση ανά εικόνα & κατώφλι ώστε να μείνουν μόνο οι γραμμές (όχι οι εσωτερικές σκιάσεις)
    max_val = mag.amax(dim=(2, 3), keepdim=True).clamp(min=1e-6)
    edges = (mag / max_val > 0.25).float()
    return edges * 2.0 - 1.0  # [0, 1] -> [-1, 1]


# ==============================================================================
# 3. Αρχιτεκτονική Mini-Pix2Pix: U-Net Generator & PatchGAN Discriminator
# ==============================================================================
class MiniUNetGenerator(nn.Module):
    """Παίρνει σκίτσο (1, 28, 28) και παράγει την πλήρη εικόνα (1, 28, 28)."""
    def __init__(self):
        super().__init__()
        # Encoder: 28x28 -> 14x14 -> 7x7
        self.enc1 = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=4, stride=2, padding=1),
            nn.LeakyReLU(0.2, inplace=True)
        )
        self.enc2 = nn.Sequential(
            nn.Conv2d(32, 64, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(64),
            nn.LeakyReLU(0.2, inplace=True)
        )
        # Bottleneck: 7x7
        self.bottleneck = nn.Sequential(
            nn.Conv2d(64, 128, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True)
        )
        # Decoder με Skip Connections: 7x7 -> 14x14 -> 28x28
        self.dec1 = nn.Sequential(
            nn.ConvTranspose2d(128 + 64, 64, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True)
        )
        self.dec2 = nn.Sequential(
            nn.ConvTranspose2d(64 + 32, 32, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True)
        )
        self.final = nn.Sequential(
            nn.Conv2d(32, 1, kernel_size=3, stride=1, padding=1),
            nn.Tanh()
        )

    def forward(self, sketch):
        e1 = self.enc1(sketch)                         # (B, 32, 14, 14)
        e2 = self.enc2(e1)                             # (B, 64,  7,  7)
        b  = self.bottleneck(e2)                       # (B, 128, 7,  7)

        d1 = self.dec1(torch.cat([b, e2], dim=1))      # (B, 64, 14, 14)
        d2 = self.dec2(torch.cat([d1, e1], dim=1))     # (B, 32, 28, 28)
        return self.final(d2)                          # (B,  1, 28, 28)


class PatchGANDiscriminator(nn.Module):
    """
    Conditional PatchGAN: δέχεται ζευγάρι [σκίτσο, εικόνα] (2 κανάλια)
    και βγάζει πίνακα 7x7 (Classification matrix) με Real/Fake ανά patch.
    """
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            # Είσοδος: (B, 2, 28, 28) -> (B, 32, 14, 14)
            nn.Conv2d(2, 32, kernel_size=4, stride=2, padding=1),
            nn.LeakyReLU(0.2, inplace=True),

            # -> (B, 64, 7, 7)
            nn.Conv2d(32, 64, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(64),
            nn.LeakyReLU(0.2, inplace=True),

            # -> (B, 128, 7, 7)
            nn.Conv2d(64, 128, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(128),
            nn.LeakyReLU(0.2, inplace=True),

            # -> (B, 1, 7, 7) — πίνακας κρίσης 7x7 patches
            nn.Conv2d(128, 1, kernel_size=3, stride=1, padding=1)
        )

    def forward(self, sketch, img):
        pair = torch.cat([sketch, img], dim=1)  # Συνένωση εισόδου + εικόνας
        return self.net(pair)


G = MiniUNetGenerator().to(device)
D = PatchGANDiscriminator().to(device)

print(f"U-Net Generator παράμετροι:      {sum(p.numel() for p in G.parameters()):,}")
print(f"PatchGAN Discriminator παράμετροι: {sum(p.numel() for p in D.parameters()):,}")


# ==============================================================================
# 4. Loss Functions & Optimizers (κλασικό Pix2Pix: GAN Loss + λ * L1 Loss)
# ==============================================================================
bce_loss = nn.BCEWithLogitsLoss()
l1_loss = nn.L1Loss()

opt_G = torch.optim.Adam(G.parameters(), lr=2e-4, betas=(0.5, 0.999))
opt_D = torch.optim.Adam(D.parameters(), lr=2e-4, betas=(0.5, 0.999))

lambda_l1 = 50.0  # Κρατάει τη δομή πιστή στο σκίτσο, ενώ το GAN loss δίνει ρεαλιστικές υφές

t0 = time.perf_counter()
print("-" * 65)


# ==============================================================================
# 5. Βρόχος Εκπαίδευσης Pix2Pix
# ==============================================================================
for epoch in range(1, epochs + 1):
    G.train()
    D.train()
    run_g, run_d = 0.0, 0.0

    for real_imgs, _ in train_loader:
        real_imgs = real_imgs.to(device)
        sketches = make_sketch(real_imgs)

        # ----- (Α) Εκπαίδευση PatchGAN Discriminator -----
        fake_imgs = G(sketches)

        pred_real = D(sketches, real_imgs)              # σχήμα: (B, 1, 7, 7)
        pred_fake = D(sketches, fake_imgs.detach())     # σχήμα: (B, 1, 7, 7)

        loss_d_real = bce_loss(pred_real, torch.ones_like(pred_real))
        loss_d_fake = bce_loss(pred_fake, torch.zeros_like(pred_fake))
        loss_D = 0.5 * (loss_d_real + loss_d_fake)

        opt_D.zero_grad()
        loss_D.backward()
        opt_D.step()

        # ----- (Β) Εκπαίδευση U-Net Generator -----
        pred_fake_for_g = D(sketches, fake_imgs)
        loss_adv = bce_loss(pred_fake_for_g, torch.ones_like(pred_fake_for_g))
        loss_pix = l1_loss(fake_imgs, real_imgs)
        loss_G = loss_adv + lambda_l1 * loss_pix

        opt_G.zero_grad()
        loss_G.backward()
        opt_G.step()

        run_g += loss_G.item()
        run_d += loss_D.item()

    print(f"Epoch {epoch:2d}/{epochs} | D Loss: {run_d/len(train_loader):.4f} | G Loss: {run_g/len(train_loader):.4f}")

print(f"\nΧρόνος εκπαίδευσης: {time.perf_counter() - t0:.1f} s")


# ==============================================================================
# 6. Αξιολόγηση & Οπτική Σύγκριση σε 5 άγνωστα σκίτσα από το Test Set
# ==============================================================================
G.eval()
real_batch, _ = next(iter(test_loader))
real_batch = real_batch[:5].to(device)
sketch_batch = make_sketch(real_batch)

with torch.no_grad():
    _ = G(sketch_batch)  # warm-up
    if device.type == "cuda":
        torch.cuda.synchronize()
    t_inf = time.perf_counter()
    fake_batch = G(sketch_batch)
    if device.type == "cuda":
        torch.cuda.synchronize()
    ms_per_img = (time.perf_counter() - t_inf) * 1000 / real_batch.size(0)

print(f"Ταχύτητα Mini-Pix2Pix ({device}): {ms_per_img:.2f} ms / εικόνα")

def to_img(t):
    return (t.squeeze().cpu().numpy() * 0.5 + 0.5).clip(0, 1)

fig, axes = plt.subplots(5, 3, figsize=(7.5, 10))
titles = ["Είσοδος: Σκίτσο (Edges)", "Mini-Pix2Pix (Παραγωγή)", "Πραγματική Εικόνα (Στόχος)"]

for row in range(5):
    imgs_row = [sketch_batch[row], fake_batch[row], real_batch[row]]
    for col, img_t in enumerate(imgs_row):
        axes[row, col].imshow(to_img(img_t), cmap="gray")
        if row == 0:
            axes[row, col].set_title(titles[col], fontsize=10, fontweight="bold")
        axes[row, col].axis("off")

plt.suptitle("Image-to-Image Translation με Mini-Pix2Pix", fontsize=13, y=0.99)
plt.tight_layout()
plt.show()
