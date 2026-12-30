# -*- coding: utf-8 -*-
"""
10. Generative Adversarial Networks — GAN (DCGAN στο MNIST)
Ενότητα σημειώσεων: 8

DCGAN με ConvTranspose2d Generator και CNN Discriminator για παραγωγή ψηφίων MNIST.
Πηγή: [] Deep Learning.ipynb ([]_deep_learning.py)
"""

# ==============================================================================
# 1. Εισαγωγή βιβλιοθηκών & έλεγχος hardware (CPU / T4 GPU)
# ==============================================================================
import time
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from torchvision.utils import make_grid
import matplotlib.pyplot as plt

torch.manual_seed(42)
np.random.seed(42)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Active device:", device)
if device.type == "cuda":
    print("GPU:", torch.cuda.get_device_name(0))


# ==============================================================================
# 2. Φόρτωση δεδομένων MNIST (κανονικοποίηση στο [-1, 1] για Tanh έξοδο)
# ==============================================================================
transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.5,), (0.5,))  # [0, 1] -> [-1, 1]
])

train_ds = datasets.MNIST(root="./data", train=True, download=True, transform=transform)
batch_size = 128
train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, drop_last=True)

print(f"Train samples: {len(train_ds)} | Batches per epoch: {len(train_loader)}")


# ==============================================================================
# 3. Αρχιτεκτονική DCGAN: Generator (G) & Discriminator (D)
# ==============================================================================
latent_dim = 100

class Generator(nn.Module):
    def __init__(self, z_dim=100):
        super().__init__()
        self.net = nn.Sequential(
            # Είσοδος: [batch, z_dim, 1, 1]
            nn.ConvTranspose2d(z_dim, 256, kernel_size=7, stride=1, padding=0, bias=False),
            nn.BatchNorm2d(256),
            nn.ReLU(True),                                          # -> [256, 7, 7]

            nn.ConvTranspose2d(256, 128, kernel_size=4, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU(True),                                          # -> [128, 14, 14]

            nn.ConvTranspose2d(128, 1, kernel_size=4, stride=2, padding=1, bias=False),
            nn.Tanh()                                               # -> [1, 28, 28] στο [-1, 1]
        )

    def forward(self, z):
        return self.net(z.view(-1, z.size(1), 1, 1))


class Discriminator(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            # Είσοδος: [batch, 1, 28, 28]
            nn.Conv2d(1, 64, kernel_size=4, stride=2, padding=1, bias=False),
            nn.LeakyReLU(0.2, inplace=True),                        # -> [64, 14, 14]

            nn.Conv2d(64, 128, kernel_size=4, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.LeakyReLU(0.2, inplace=True),                        # -> [128, 7, 7]

            nn.Flatten(),                                           # -> 128 * 7 * 7 = 6272
            nn.Linear(128 * 7 * 7, 1)                               # Ωμό logit (με BCEWithLogitsLoss)
        )

    def forward(self, x):
        return self.net(x)


# Αρχικοποίηση βαρών σύμφωνα με το paper του DCGAN
def weights_init(m):
    if isinstance(m, (nn.Conv2d, nn.ConvTranspose2d)):
        nn.init.normal_(m.weight.data, 0.0, 0.02)
    elif isinstance(m, nn.BatchNorm2d):
        nn.init.normal_(m.weight.data, 1.0, 0.02)
        nn.init.constant_(m.bias.data, 0)

G = Generator(latent_dim).to(device)
D = Discriminator().to(device)
G.apply(weights_init)
D.apply(weights_init)

print(f"Generator παράμετροι:     {sum(p.numel() for p in G.parameters()):,}")
print(f"Discriminator παράμετροι: {sum(p.numel() for p in D.parameters()):,}")


# ==============================================================================
# 4. Συνάρτηση απώλειας (BCEWithLogitsLoss) & Optimizers (Adam με beta1=0.5)
# ==============================================================================
criterion = nn.BCEWithLogitsLoss()
lr = 2e-4
opt_G = torch.optim.Adam(G.parameters(), lr=lr, betas=(0.5, 0.999))
opt_D = torch.optim.Adam(D.parameters(), lr=lr, betas=(0.5, 0.999))

# Σταθερός θόρυβος για να παρακολουθούμε την εξέλιξη των ΙΔΙΩΝ ψηφίων ανά epoch
fixed_noise = torch.randn(16, latent_dim, device=device)


# ==============================================================================
# 5. Ανταγωνιστικός βρόχος εκπαίδευσης (Training Loop)
# ==============================================================================
epochs = 10  # Συνιστάται T4 GPU (~1–1.5 λεπτό). Σε CPU είναι πιο αργό.
g_losses, d_losses = [], []
snapshots = []

t0 = time.perf_counter()
for epoch in range(1, epochs + 1):
    G.train()
    D.train()
    running_g, running_d = 0.0, 0.0

    for real_imgs, _ in train_loader:
        real_imgs = real_imgs.to(device)
        b_size = real_imgs.size(0)

        # Ετικέτες (με ελαφρύ label smoothing 0.9 στα real για μεγαλύτερη σταθερότητα)
        real_labels = torch.full((b_size, 1), 0.9, device=device)
        fake_labels = torch.zeros((b_size, 1), device=device)

        # --- Βήμα Α: Εκπαίδευση Discriminator (maximize log(D(x)) + log(1 - D(G(z)))) ---
        opt_D.zero_grad()
        out_real = D(real_imgs)
        loss_real = criterion(out_real, real_labels)

        noise = torch.randn(b_size, latent_dim, device=device)
        fake_imgs = G(noise)
        out_fake = D(fake_imgs.detach())  # detach() ώστε να μην ενημερωθεί ο G εδώ
        loss_fake = criterion(out_fake, fake_labels)

        loss_D = loss_real + loss_fake
        loss_D.backward()
        opt_D.step()

        # --- Βήμα Β: Εκπαίδευση Generator (ξεγελάει τον D ώστε να τα πει real=1.0) ---
        opt_G.zero_grad()
        out_fake_for_G = D(fake_imgs)
        loss_G = criterion(out_fake_for_G, torch.ones((b_size, 1), device=device))
        loss_G.backward()
        opt_G.step()

        running_d += loss_D.item()
        running_g += loss_G.item()

    avg_d = running_d / len(train_loader)
    avg_g = running_g / len(train_loader)
    d_losses.append(avg_d)
    g_losses.append(avg_g)

    print(f"Epoch {epoch:2d}/{epochs} | D Loss: {avg_d:.4f} | G Loss: {avg_g:.4f}")

    # Αποθήκευση δείγματος παραγόμενων εικόνων στα epochs 1, 5 και τελευταίο
    if epoch in (1, max(1, epochs // 2), epochs):
        G.eval()
        with torch.no_grad():
            gen = G(fixed_noise).cpu()
            snapshots.append((epoch, gen))

print(f"\nΣυνολικός χρόνος εκπαίδευσης: {time.perf_counter() - t0:.2f} s")


# ==============================================================================
# 6. Οπτικοποίηση: Καμπύλες Loss & Εξέλιξη παραγόμενων ψηφίων
# ==============================================================================
plt.figure(figsize=(7, 3.8))
plt.plot(range(1, epochs + 1), d_losses, label="Discriminator Loss")
plt.plot(range(1, epochs + 1), g_losses, label="Generator Loss")
plt.title("Εκπαίδευση DCGAN (MNIST)")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()
plt.show()

fig, axes = plt.subplots(1, len(snapshots), figsize=(4.2 * len(snapshots), 4.2))
if len(snapshots) == 1:
    axes = [axes]

for ax, (ep, imgs) in zip(axes, snapshots):
    # Απο-κανονικοποίηση [-1, 1] -> [0, 1] για εμφάνιση
    grid = make_grid(imgs, nrow=4, normalize=True, value_range=(-1, 1))
    ax.imshow(grid.permute(1, 2, 0).numpy(), cmap="gray")
    ax.set_title(f"Epoch {ep}")
    ax.axis("off")

plt.suptitle("Παραγόμενα ψηφία από σταθερό θόρυβο (fixed_noise)")
plt.tight_layout()
plt.show()
