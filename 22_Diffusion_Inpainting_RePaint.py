# -*- coding: utf-8 -*-
"""
22. Επεξεργασία Εικόνων — Inpainting με Diffusion (RePaint)
Ενότητα σημειώσεων: 10.4

Αλγόριθμος RePaint για Inpainting/Outpainting σε Fashion-MNIST με resampling και mask recombination χωρίς επανεκπαίδευση.
Πηγή: [] Deep Learning.ipynb ([]_deep_learning.py)
"""

# ==============================================================================
# 1. Εισαγωγές & έλεγχος συσκευής (συνιστάται T4 GPU)
# ==============================================================================
import time
import math
import numpy as np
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
# 2. Φόρτωση Fashion-MNIST ([-1, 1])
# ==============================================================================
transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.5,), (0.5,))  # [0, 1] -> [-1, 1]
])

train_full = datasets.FashionMNIST(root="./data", train=True, download=True, transform=transform)
test_ds = datasets.FashionMNIST(root="./data", train=False, download=True, transform=transform)

if device.type == "cuda":
    train_ds = train_full
    epochs = 10
else:
    print("Προσοχή: Τρέχεις σε CPU — χρησιμοποιώ 10.000 δείγματα & 5 epochs για ταχύτητα.")
    train_ds = Subset(train_full, range(10000))
    epochs = 5

train_loader = DataLoader(train_ds, batch_size=128, shuffle=True, drop_last=True)
test_loader = DataLoader(test_ds, batch_size=16, shuffle=True)


# ==============================================================================
# 3. Noise Schedule & Forward Diffusion (q_sample)
# ==============================================================================
T = 200
betas = torch.linspace(1e-4, 0.02, T, device=device)
alphas = 1.0 - betas
alphas_cumprod = torch.cumprod(alphas, dim=0)
sqrt_alphas_cumprod = torch.sqrt(alphas_cumprod)
sqrt_one_minus_alphas_cumprod = torch.sqrt(1.0 - alphas_cumprod)

def q_sample(x_0, t, noise=None):
    if noise is None:
        noise = torch.randn_like(x_0)
    sqrt_ab = sqrt_alphas_cumprod[t].view(-1, 1, 1, 1)
    sqrt_1mab = sqrt_one_minus_alphas_cumprod[t].view(-1, 1, 1, 1)
    return sqrt_ab * x_0 + sqrt_1mab * noise


# ==============================================================================
# 4. Απλό, κανονικό TinyUNet (ΔΕΝ ξέρει τίποτα για μάσκες στην εκπαίδευση!)
# ==============================================================================
class SinusoidalPosEmb(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, t):
        half = self.dim // 2
        freqs = torch.exp(-math.log(10000) * torch.arange(half, device=t.device) / max(half - 1, 1))
        args = t.float().unsqueeze(1) * freqs.unsqueeze(0)
        return torch.cat([torch.sin(args), torch.cos(args)], dim=-1)


class ConvBlock(nn.Module):
    def __init__(self, in_ch, out_ch, time_dim):
        super().__init__()
        self.conv1 = nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1)
        self.gn1 = nn.GroupNorm(8, out_ch)
        self.conv2 = nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1)
        self.gn2 = nn.GroupNorm(8, out_ch)
        self.time_mlp = nn.Linear(time_dim, out_ch)

    def forward(self, x, t_emb):
        h = F.silu(self.gn1(self.conv1(x)))
        h = h + self.time_mlp(F.silu(t_emb)).unsqueeze(-1).unsqueeze(-1)
        return F.silu(self.gn2(self.conv2(h)))


class TinyUNet(nn.Module):
    def __init__(self, base_ch=64, time_dim=64):
        super().__init__()
        self.time_emb = nn.Sequential(
            SinusoidalPosEmb(time_dim),
            nn.Linear(time_dim, time_dim),
            nn.SiLU(),
        )
        self.enc1 = ConvBlock(1, base_ch, time_dim)
        self.down1 = nn.Conv2d(base_ch, base_ch, kernel_size=4, stride=2, padding=1)
        self.enc2 = ConvBlock(base_ch, base_ch * 2, time_dim)
        self.down2 = nn.Conv2d(base_ch * 2, base_ch * 2, kernel_size=4, stride=2, padding=1)
        self.mid = ConvBlock(base_ch * 2, base_ch * 2, time_dim)
        self.up1 = nn.ConvTranspose2d(base_ch * 2, base_ch * 2, kernel_size=4, stride=2, padding=1)
        self.dec1 = ConvBlock(base_ch * 4, base_ch, time_dim)
        self.up2 = nn.ConvTranspose2d(base_ch, base_ch, kernel_size=4, stride=2, padding=1)
        self.dec2 = ConvBlock(base_ch * 2, base_ch, time_dim)
        self.out = nn.Conv2d(base_ch, 1, kernel_size=1)

    def forward(self, x, t):
        t_emb = self.time_emb(t)
        e1 = self.enc1(x, t_emb)
        e2 = self.enc2(self.down1(e1), t_emb)
        m  = self.mid(self.down2(e2), t_emb)
        d1 = self.dec1(torch.cat([self.up1(m), e2], dim=1), t_emb)
        d2 = self.dec2(torch.cat([self.up2(d1), e1], dim=1), t_emb)
        return self.out(d2)


model = TinyUNet(base_ch=64, time_dim=64).to(device)
optimizer = torch.optim.AdamW(model.parameters(), lr=2e-4)

# ==============================================================================
# 5. Κανονική Εκπαίδευση DDPM (χωρίς καμία μάσκα)
# ==============================================================================
t0 = time.perf_counter()
print("-" * 60)
for epoch in range(1, epochs + 1):
    model.train()
    running_loss = 0.0
    for x_0, _ in train_loader:
        x_0 = x_0.to(device)
        t = torch.randint(0, T, (x_0.size(0),), device=device, dtype=torch.long)
        noise = torch.randn_like(x_0)
        x_t = q_sample(x_0, t, noise=noise)

        loss = F.mse_loss(model(x_t, t), noise)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        running_loss += loss.item()

    print(f"Epoch {epoch:2d}/{epochs} | Noise MSE Loss: {running_loss / len(train_loader):.4f}")

print(f"\nΟλοκληρώθηκε σε {time.perf_counter() - t0:.1f} s!")


# ==============================================================================
# 6. Αλγόριθμος RePaint (Inpainting με Mask Recombination & Resampling)
# ==============================================================================
@torch.no_grad()
def repaint_inpaint(model, x_orig, mask, resample_steps=3, save_steps=(199, 150, 100, 50, 20, 0)):
    """
    x_orig: αρχικές εικόνες (B, 1, 28, 28)
    mask:   δυαδική μάσκα (B, 1, 28, 28) όπου 1 = κρατάμε, 0 = σβήνουμε/συμπληρώνουμε
    resample_steps (U): πόσες φορές επαναλαμβάνουμε κάθε βήμα για ομαλή ένωση στα όρια
    """
    model.eval()
    b = x_orig.size(0)
    x = torch.randn_like(x_orig)  # Ξεκινάμε από καθαρό θόρυβο
    snapshots = []

    for i in reversed(range(T)):
        t_cur = torch.full((b,), i, device=device, dtype=torch.long)

        for u in range(resample_steps):
            # 1) Reverse βήμα για το ΑΓΝΩΣΤΟ (σβησμένο) τμήμα
            pred_noise = model(x, t_cur)
            beta_t = betas[i]
            alpha_t = alphas[i]
            sqrt_1mab = sqrt_one_minus_alphas_cumprod[i]

            mean = (1.0 / torch.sqrt(alpha_t)) * (x - (beta_t / sqrt_1mab) * pred_noise)
            if i > 0:
                x_unknown = mean + torch.sqrt(beta_t) * torch.randn_like(x)
                # 2) Forward θόρυβος στο ΓΝΩΣΤΟ τμήμα στο ίδιο επίπεδο t-1
                t_prev = torch.full((b,), i - 1, device=device, dtype=torch.long)
                x_known = q_sample(x_orig, t_prev)
            else:
                x_unknown = mean
                x_known = x_orig

            # 3) Συνδυασμός: γνωστό μέρος από x_orig + άγνωστο από το U-Net
            x = mask * x_known + (1.0 - mask) * x_unknown

            # 4) RePaint Resampling: 1 βήμα πίσω στον θόρυβο (t-1 -> t) για καλύτερη εναρμόνιση
            if u < resample_steps - 1 and i > 0:
                x = torch.sqrt(alpha_t) * x + torch.sqrt(beta_t) * torch.randn_like(x)

        if i in save_steps:
            snapshots.append((i, x.clamp(-1, 1).cpu()))

    return x.clamp(-1, 1).cpu(), snapshots


# ==============================================================================
# 7. Δοκιμή σε 5 άγνωστες εικόνες (3 με σβησμένο το δεξί μισό + 2 με τρύπα στο κέντρο)
# ==============================================================================
test_imgs, _ = next(iter(test_loader))
test_imgs = test_imgs[:5].to(device)

# Δημιουργία μασκών (1 = κρατάμε, 0 = σβήνουμε)
masks = torch.ones_like(test_imgs)
masks[0:3, :, :, 14:] = 0.0        # Σβήνουμε όλο το δεξί μισό (Outpainting / Half-mask)
masks[3:5, :, 7:21, 7:21] = 0.0    # Σβήνουμε ένα τετράγωνο 14x14 στο κέντρο (Inpainting)

# Τρέχουμε το RePaint 2 φορές με διαφορετικό τυχαίο θόρυβο -> 2 διαφορετικές συμπληρώσεις!
torch.manual_seed(101)
inpaint_1, snaps_1 = repaint_inpaint(model, test_imgs, masks, resample_steps=3)

torch.manual_seed(202)
inpaint_2, _ = repaint_inpaint(model, test_imgs, masks, resample_steps=3)


# ==============================================================================
# 8. Οπτικοποίηση: Σταδιακή συμπλήρωση & σύγκριση 2 διαφορετικών αποτελεσμάτων
# ==============================================================================
def to_rgb_masked(img_t, mask_t):
    """Βάφει γαλάζια την περιοχή που σβήστηκε (mask == 0) για να φαίνεται καθαρά."""
    img = (img_t.squeeze().cpu().numpy() * 0.5 + 0.5).clip(0, 1)
    m = mask_t.squeeze().cpu().numpy()
    rgb = np.stack([img, img, img], axis=-1)
    rgb[m == 0] = [0.45, 0.55, 0.88]
    return rgb

def to_gray(img_t):
    return (img_t.squeeze().cpu().numpy() * 0.5 + 0.5).clip(0, 1)

# Γράφημα Α: Πώς «γεννιέται» το σβησμένο μισό από t=199 -> t=0
fig, axes = plt.subplots(1, len(snaps_1) + 1, figsize=(13, 2.3))
axes[0].imshow(to_rgb_masked(test_imgs[0], masks[0]))
axes[0].set_title("Masked Input")
axes[0].axis("off")
for ax, (st, imgs) in zip(axes[1:], snaps_1):
    ax.imshow(to_gray(imgs[0]), cmap="gray")
    ax.set_title(f"t = {st}")
    ax.axis("off")
plt.suptitle("RePaint: Σταδιακή συμπλήρωση του σβησμένου τμήματος")
plt.tight_layout()
plt.show()

# Γράφημα Β: Σύγκριση 5 δειγμάτων (Input | RePaint #1 | RePaint #2 | Original)
fig, axes = plt.subplots(5, 4, figsize=(8.5, 10))
titles = ["Είσοδος (Μάσκα)", "RePaint #1", "RePaint #2", "Πραγματική Εικόνα"]

for row in range(5):
    axes[row, 0].imshow(to_rgb_masked(test_imgs[row], masks[row]))
    axes[row, 1].imshow(to_gray(inpaint_1[row]), cmap="gray")
    axes[row, 2].imshow(to_gray(inpaint_2[row]), cmap="gray")
    axes[row, 3].imshow(to_gray(test_imgs[row]), cmap="gray")
    for col in range(4):
        if row == 0:
            axes[row, col].set_title(titles[col], fontsize=10, fontweight="bold")
        axes[row, col].axis("off")

plt.suptitle("Inpainting με RePaint (Σειρές 1–3: δεξί μισό | Σειρές 4–5: κεντρική τρύπα)", fontsize=11, y=0.995)
plt.tight_layout()
plt.show()
