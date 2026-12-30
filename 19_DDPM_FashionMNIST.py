# -*- coding: utf-8 -*-
"""
19. DDPM σε Fashion-MNIST (TinyUNet 64ch)
Ενότητα σημειώσεων: 10.1

DDPM με μεγαλύτερο TinyUNet (base_ch=64) για παραγωγή ρούχων/παπουτσιών Fashion-MNIST από καθαρό θόρυβο.
Πηγή: [] Deep Learning.ipynb ([]_deep_learning.py)
"""

# ==============================================================================
# 1. Εισαγωγή βιβλιοθηκών & έλεγχος hardware (συνιστάται T4 GPU)
# ==============================================================================
import time
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from torchvision.utils import make_grid
import matplotlib.pyplot as plt

torch.manual_seed(42)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Active device:", device)
if device.type == "cuda":
    print("GPU:", torch.cuda.get_device_name(0))

class_names = [
    "T-shirt/top", "Trouser", "Pullover", "Dress", "Coat",
    "Sandal", "Shirt", "Sneaker", "Bag", "Ankle boot"
]


# ==============================================================================
# 2. Φόρτωση δεδομένων Fashion-MNIST (κανονικοποίηση στο [-1, 1])
# ==============================================================================
transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.5,), (0.5,))  # [0, 1] -> [-1, 1]
])

train_ds = datasets.FashionMNIST(root="./data", train=True, download=True, transform=transform)
batch_size = 128
train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, drop_last=True)

print(f"Train samples: {len(train_ds)} | Batches per epoch: {len(train_loader)}")


# ==============================================================================
# 3. Πρόγραμμα θορύβου (Noise Schedule) & Forward Diffusion (q_sample)
# ==============================================================================
T = 200  # Πλήθος βημάτων διάχυσης
betas = torch.linspace(1e-4, 0.02, T, device=device)
alphas = 1.0 - betas
alphas_cumprod = torch.cumprod(alphas, dim=0)
sqrt_alphas_cumprod = torch.sqrt(alphas_cumprod)
sqrt_one_minus_alphas_cumprod = torch.sqrt(1.0 - alphas_cumprod)

def q_sample(x_0, t, noise=None):
    """Μεταφέρει απευθείας μια καθαρή εικόνα x_0 στο βήμα t χωρίς loop."""
    if noise is None:
        noise = torch.randn_like(x_0)
    sqrt_ab = sqrt_alphas_cumprod[t].view(-1, 1, 1, 1)
    sqrt_1mab = sqrt_one_minus_alphas_cumprod[t].view(-1, 1, 1, 1)
    return sqrt_ab * x_0 + sqrt_1mab * noise


# Γρήγορη οπτικοποίηση της Forward διαδικασίας σε ένα ρούχο/παπούτσι
sample_img, sample_label = train_ds[0]
sample_img = sample_img.unsqueeze(0).to(device)
steps_to_show = [0, 25, 60, 110, 150, T - 1]

fig, axes = plt.subplots(1, len(steps_to_show), figsize=(12, 2.2))
for ax, st in zip(axes, steps_to_show):
    t_tensor = torch.tensor([st], device=device, dtype=torch.long)
    noised = q_sample(sample_img, t_tensor)[0, 0].cpu()
    ax.imshow(noised.clamp(-1, 1), cmap="gray")
    ax.set_title(f"t = {st}")
    ax.axis("off")
plt.suptitle(f"Forward Diffusion ({class_names[sample_label]}): Σταδιακή προσθήκη θορύβου")
plt.tight_layout()
plt.show()


# ==============================================================================
# 4. Sinusoidal Time Embedding & μικρό U-Net για πρόβλεψη θορύβου
# ==============================================================================
class SinusoidalPosEmb(nn.Module):
    """Κωδικοποιεί το ακέραιο βήμα t σε διάνυσμα ώστε το U-Net να ξέρει πόσο θόρυβο έχει η εικόνα."""
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, t):
        half = self.dim // 2
        freqs = torch.exp(
            -math.log(10000) * torch.arange(half, device=t.device) / max(half - 1, 1)
        )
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
        # Προσθήκη της πληροφορίας χρόνου t σε κάθε feature map
        h = h + self.time_mlp(F.silu(t_emb)).unsqueeze(-1).unsqueeze(-1)
        h = F.silu(self.gn2(self.conv2(h)))
        return h


class TinyUNet(nn.Module):
    def __init__(self, base_ch=64, time_dim=64):
        super().__init__()
        self.time_emb = nn.Sequential(
            SinusoidalPosEmb(time_dim),
            nn.Linear(time_dim, time_dim),
            nn.SiLU(),
        )

        # Encoder (28x28 -> 14x14 -> 7x7)
        self.enc1 = ConvBlock(1, base_ch, time_dim)
        self.down1 = nn.Conv2d(base_ch, base_ch, kernel_size=4, stride=2, padding=1)

        self.enc2 = ConvBlock(base_ch, base_ch * 2, time_dim)
        self.down2 = nn.Conv2d(base_ch * 2, base_ch * 2, kernel_size=4, stride=2, padding=1)

        # Bottleneck (7x7)
        self.mid = ConvBlock(base_ch * 2, base_ch * 2, time_dim)

        # Decoder (7x7 -> 14x14 -> 28x28) με skip connections
        self.up1 = nn.ConvTranspose2d(base_ch * 2, base_ch * 2, kernel_size=4, stride=2, padding=1)
        self.dec1 = ConvBlock(base_ch * 4, base_ch, time_dim)

        self.up2 = nn.ConvTranspose2d(base_ch, base_ch, kernel_size=4, stride=2, padding=1)
        self.dec2 = ConvBlock(base_ch * 2, base_ch, time_dim)

        # Έξοδος: ο προβλεπόμενος θόρυβος (ίδιο σχήμα με την εικόνα εισόδου)
        self.out = nn.Conv2d(base_ch, 1, kernel_size=1)

    def forward(self, x, t):
        t_emb = self.time_emb(t)

        e1 = self.enc1(x, t_emb)                 # [B, 64, 28, 28]
        e2 = self.enc2(self.down1(e1), t_emb)    # [B, 128, 14, 14]
        m  = self.mid(self.down2(e2), t_emb)     # [B, 128, 7, 7]

        d1 = self.up1(m)                         # [B, 128, 14, 14]
        d1 = self.dec1(torch.cat([d1, e2], dim=1), t_emb)

        d2 = self.up2(d1)                        # [B, 64, 28, 28]
        d2 = self.dec2(torch.cat([d2, e1], dim=1), t_emb)

        return self.out(d2)

# base_ch=64 για να αποτυπώνει καλύτερα τις λεπτομέρειες των ρούχων
model = TinyUNet(base_ch=64, time_dim=64).to(device)
n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
print(f"TinyUNet παράμετροι: {n_params:,}")


# ==============================================================================
# 5. Εκπαίδευση DDPM (πρόβλεψη του θορύβου ε με MSE Loss)
# ==============================================================================
epochs = 12  # Σε T4 GPU ~2–3 λεπτά. Για ακόμα πιο καθαρές υφές ανέβασε στα 20 epochs.
optimizer = torch.optim.AdamW(model.parameters(), lr=2e-4)
loss_history = []

t0 = time.perf_counter()
for epoch in range(1, epochs + 1):
    model.train()
    running_loss = 0.0

    for x_0, _ in train_loader:
        x_0 = x_0.to(device)
        b = x_0.size(0)

        # Επιλέγουμε τυχαίο βήμα t για κάθε εικόνα του batch
        t = torch.randint(0, T, (b,), device=device, dtype=torch.long)
        noise = torch.randn_like(x_0)
        x_t = q_sample(x_0, t, noise=noise)

        # Το δίκτυο προσπαθεί να προβλέψει ακριβώς τον θόρυβο που προστέθηκε
        pred_noise = model(x_t, t)
        loss = F.mse_loss(pred_noise, noise)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        running_loss += loss.item()

    avg_loss = running_loss / len(train_loader)
    loss_history.append(avg_loss)
    print(f"Epoch {epoch:2d}/{epochs} | Noise MSE Loss: {avg_loss:.4f}")

print(f"\nΣυνολικός χρόνος εκπαίδευσης: {time.perf_counter() - t0:.2f} s")


# ==============================================================================
# 6. Reverse Diffusion (Sampling): Παραγωγή ρούχων από καθαρό θόρυβο
# ==============================================================================
@torch.no_grad()
def sample_ddpm(model, n_samples=16, save_steps=(199, 150, 100, 50, 20, 0)):
    model.eval()
    x = torch.randn(n_samples, 1, 28, 28, device=device)
    snapshots = []

    for i in reversed(range(T)):
        t = torch.full((n_samples,), i, device=device, dtype=torch.long)
        pred_noise = model(x, t)

        beta_t = betas[i]
        alpha_t = alphas[i]
        sqrt_one_minus_ab_t = sqrt_one_minus_alphas_cumprod[i]

        # Ενημέρωση μέσης τιμής προς το x_{t-1}
        mean = (1.0 / torch.sqrt(alpha_t)) * (x - (beta_t / sqrt_one_minus_ab_t) * pred_noise)

        if i > 0:
            z = torch.randn_like(x)
            x = mean + torch.sqrt(beta_t) * z
        else:
            x = mean

        if i in save_steps:
            snapshots.append((i, x.clamp(-1, 1).cpu()))

    return x.clamp(-1, 1).cpu(), snapshots

generated, snapshots = sample_ddpm(model, n_samples=16)


# ==============================================================================
# 7. Οπτικοποίηση: Loss, βήματα αποθορυβοποίησης & τελικά παραγόμενα ρούχα
# ==============================================================================
plt.figure(figsize=(6.5, 3.5))
plt.plot(range(1, epochs + 1), loss_history, marker="o", color="#0275d8")
plt.title("DDPM Training Loss — Fashion-MNIST (Noise Prediction MSE)")
plt.xlabel("Epoch")
plt.ylabel("MSE Loss")
plt.grid(alpha=0.3)
plt.tight_layout()
plt.show()

# Εξέλιξη μίας εικόνας από τον θόρυβο (t=199) στο καθαρό ρούχο (t=0)
fig, axes = plt.subplots(1, len(snapshots), figsize=(12, 2.2))
for ax, (st, imgs) in zip(axes, snapshots):
    ax.imshow(imgs[0, 0], cmap="gray")
    ax.set_title(f"t = {st}")
    ax.axis("off")
plt.suptitle("Reverse Diffusion: Σταδιακή αποθορυβοποίηση ενός δείγματος Fashion-MNIST")
plt.tight_layout()
plt.show()

# Τελικό πλέγμα 4x4 παραγόμενων ρούχων/παπουτσιών
grid = make_grid(generated, nrow=4, normalize=True, value_range=(-1, 1))
plt.figure(figsize=(5, 5))
plt.imshow(grid.permute(1, 2, 0).numpy())
plt.title("Νέα δείγματα Fashion-MNIST από καθαρό θόρυβο (DDPM)")
plt.axis("off")
plt.tight_layout()
plt.show()
