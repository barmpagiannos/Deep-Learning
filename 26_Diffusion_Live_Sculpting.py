# -*- coding: utf-8 -*-
"""
26. Πώς το Μοντέλο Σμιλεύει τον Θόρυβο (Diffusion Live Sculpting)
Ενότητα σημειώσεων: 10.8

Ζωντανή οπτικοποίηση της διαδικασίας Reverse Diffusion σε MNIST (τρέχουσα εικόνα x_t vs πρόβλεψη καθαρής x̂_0).
Πηγή: [] Deep Learning.ipynb ([]_deep_learning.py)
"""

# ==============================================================================
# ΚΕΛΙ: Diffusion Live Sculpting (Από τον Καθαρό Θόρυβο στην Εικόνα)
# ==============================================================================
import time
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms
import matplotlib.pyplot as plt
try:
    from IPython.display import clear_output
except ImportError:
    def clear_output(wait=False):
        pass

torch.manual_seed(42)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Active device:", device)
if device.type == "cuda":
    print("GPU:", torch.cuda.get_device_name(0))


# ==============================================================================
# 1. Δεδομένα MNIST ([-1, 1]) & αυτόματη προσαρμογή για GPU / CPU
# ==============================================================================
transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.5,), (0.5,))  # [0, 1] -> [-1, 1]
])

train_full = datasets.MNIST(root="./data", train=True, download=True, transform=transform)

if device.type == "cuda":
    train_ds = train_full
    epochs = 8
else:
    print("CPU mode: χρησιμοποιώ 10.000 δείγματα & 5 epochs για πιο γρήγορη εκτέλεση.")
    train_ds = Subset(train_full, range(10000))
    epochs = 5

train_loader = DataLoader(train_ds, batch_size=128, shuffle=True, drop_last=True)


# ==============================================================================
# 2. Noise Schedule & Forward Diffusion (q_sample)
# ==============================================================================
T = 200  # 200 βήματα θορύβου / αποθορυβοποίησης
betas = torch.linspace(1e-4, 0.035, T, device=device)
alphas = 1.0 - betas
alphas_cumprod = torch.cumprod(alphas, dim=0)
sqrt_ab = torch.sqrt(alphas_cumprod)
sqrt_1mab = torch.sqrt(1.0 - alphas_cumprod)

def q_sample(x_0, t, noise=None):
    if noise is None:
        noise = torch.randn_like(x_0)
    return sqrt_ab[t].view(-1, 1, 1, 1) * x_0 + sqrt_1mab[t].view(-1, 1, 1, 1) * noise


# ==============================================================================
# 3. Μικρό U-Net για πρόβλεψη θορύβου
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
    def __init__(self, base_ch=32, time_dim=64):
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


model = TinyUNet(base_ch=32, time_dim=64).to(device)
optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4)


# ==============================================================================
# 4. Εκπαίδευση του U-Net (μαθαίνει να προβλέπει τον θόρυβο)
# ==============================================================================
print("\n--- Φάση 1: Εκπαίδευση U-Net (θα ακολουθήσει η ζωντανή γλυπτική!) ---")
t0 = time.perf_counter()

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

    print(f"  Epoch {epoch:2d}/{epochs} | Noise MSE Loss: {running_loss / len(train_loader):.4f}")

print(f"Εκπαίδευση ολοκληρώθηκε σε {time.perf_counter() - t0:.1f} s! Ξεκινάει το Reverse Diffusion...")
time.sleep(1.0)


# ==============================================================================
# 5. Ζωντανή Γλυπτική (Reverse Diffusion): Από Καθαρό Θόρυβο (t=199) -> t=0
# ==============================================================================
def to_img_batch(tensor_4d):
    return (tensor_4d.clamp(-1, 1).squeeze(1).cpu().numpy() * 0.5 + 0.5)

def show_live_frame(cur_imgs, guess_imgs, step_t, noise_pct):
    clear_output(wait=True)
    fig, axes = plt.subplots(2, 4, figsize=(10.5, 5.4))

    for col in range(4):
        # Πάνω σειρά: η τρέχουσα θορυβώδης εικόνα x_t
        axes[0, col].imshow(cur_imgs[col], cmap="gray", vmin=0, vmax=1)
        axes[0, col].set_title(f"Δείγμα #{col + 1}", fontsize=10, fontweight="bold")
        axes[0, col].set_xticks([])
        axes[0, col].set_yticks([])

        # Κάτω σειρά: τι «μαντεύει» το U-Net ότι κρύβεται μέσα (x̂_0)
        axes[1, col].imshow(guess_imgs[col], cmap="gray", vmin=0, vmax=1)
        axes[1, col].set_xticks([])
        axes[1, col].set_yticks([])

    axes[0, 0].set_ylabel("Τρέχουσα εικόνα\n(x_t)", fontsize=10, fontweight="bold")
    axes[1, 0].set_ylabel("Πρόβλεψη U-Net\n(καθαρή x̂_0)", fontsize=10, fontweight="bold", color="#1f618d")

    status = "ΤΕΛΙΚΗ ΕΙΚΟΝΑ!" if step_t == 0 else f"Βήμα t = {step_t:3d}/{T - 1} | Υπόλοιπος θόρυβος: ~{noise_pct:4.1f}%"
    plt.suptitle(f"Ζωντανή Αποθορυβοποίηση (Diffusion) — {status}", fontsize=12, fontweight="bold")
    plt.tight_layout()
    plt.show()


# Ποια βήματα θα δείξουμε ζωντανά (πιο πυκνά στο τέλος όπου σχηματίζονται οι λεπτομέρειες)
live_steps = set(range(20, T, 15)) | {199, 15, 10, 6, 3, 1, 0}
filmstrip_steps = [199, 140, 90, 50, 25, 10, 0]
filmstrip = []

model.eval()
torch.manual_seed(7)  # Σταθερό seed για καθαρά, ωραία ψηφία (άλλαξέ το για νέα!)

with torch.no_grad():
    # Ξεκινάμε από 4 εικόνες εντελώς τυχαίου Γκαουσιανού θορύβου
    x = torch.randn(4, 1, 28, 28, device=device)

    for i in reversed(range(T)):
        t = torch.full((4,), i, device=device, dtype=torch.long)
        pred_noise = model(x, t)

        # Εκτίμηση της καθαρής εικόνας x̂_0 από το τρέχον x_t και τον προβλεπόμενο θόρυβο
        pred_x0 = ((x - sqrt_1mab[i] * pred_noise) / sqrt_ab[i]).clamp(-1, 1)

        if i > 0:
            noise_pct = (1.0 - alphas_cumprod[i].item()) * 100.0
            if i in filmstrip_steps:
                filmstrip.append((i, to_img_batch(x)[0], to_img_batch(pred_x0)[0], noise_pct))
            if i in live_steps:
                show_live_frame(to_img_batch(x), to_img_batch(pred_x0), i, noise_pct)
                time.sleep(0.35)

        # Ένα βήμα αφαίρεσης θορύβου (x_t -> x_{t-1})
        mean = (1.0 / torch.sqrt(alphas[i])) * (x - (betas[i] / sqrt_1mab[i]) * pred_noise)
        if i > 0:
            x = mean + torch.sqrt(betas[i]) * torch.randn_like(x)
        else:
            x = mean  # Τελική καθαρή εικόνα (t = 0)
            final_np = to_img_batch(x)
            filmstrip.append((0, final_np[0], final_np[0], 0.0))
            show_live_frame(final_np, final_np, 0, 0.0)


# ==============================================================================
# 6. Τελικό «Φιλμ» Εξέλιξης της Εικόνας #1 (από t=199 σε t=0)
# ==============================================================================
n_cols = len(filmstrip)
fig, axes = plt.subplots(2, n_cols, figsize=(2.1 * n_cols, 4.4))

for col, (st, cur_img, guess_img, npct) in enumerate(filmstrip):
    title = "Τελική (t=0)" if st == 0 else f"t = {st}\n(~{npct:.0f}% θόρ.)"

    axes[0, col].imshow(cur_img, cmap="gray", vmin=0, vmax=1)
    axes[0, col].set_title(title, fontsize=9, fontweight="bold")
    axes[0, col].set_xticks([])
    axes[0, col].set_yticks([])

    axes[1, col].imshow(guess_img, cmap="gray", vmin=0, vmax=1)
    axes[1, col].set_xticks([])
    axes[1, col].set_yticks([])

axes[0, 0].set_ylabel("Εικόνα x_t", fontsize=9.5, fontweight="bold")
axes[1, 0].set_ylabel("Εκτίμηση x̂_0", fontsize=9.5, fontweight="bold", color="#1f618d")
plt.suptitle("Πορεία της Εικόνας #1: Πώς το Diffusion Model σμιλεύει τον θόρυβο", fontsize=12, fontweight="bold")
plt.tight_layout()
plt.show()
