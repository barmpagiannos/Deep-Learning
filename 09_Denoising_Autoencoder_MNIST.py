# -*- coding: utf-8 -*-
"""
09. Autoencoders (Συμπίεση & Denoising στο MNIST)
Ενότητα σημειώσεων: 7

Denoising Autoencoder στο MNIST για απομάκρυνση θορύβου και παρεμβολή (interpolation) στον λανθάνοντα χώρο.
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
import matplotlib.pyplot as plt

torch.manual_seed(42)
np.random.seed(42)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Active device:", device)
if device.type == "cuda":
    print("GPU:", torch.cuda.get_device_name(0))


# ==============================================================================
# 2. Φόρτωση δεδομένων MNIST (τιμές pixel στο [0, 1])
# ==============================================================================
transform = transforms.ToTensor()  # Μετατρέπει την εικόνα σε tensor [1, 28, 28] στο [0.0, 1.0]

train_ds = datasets.MNIST(root="./data", train=True, download=True, transform=transform)
test_ds  = datasets.MNIST(root="./data", train=False, download=True, transform=transform)

batch_size = 128
train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
test_loader  = DataLoader(test_ds, batch_size=batch_size, shuffle=False)

print(f"Train samples: {len(train_ds)} | Test samples: {len(test_ds)}")


# ==============================================================================
# 3. Βοηθητική συνάρτηση προσθήκης θορύβου (για Denoising Autoencoder)
# ==============================================================================
def add_noise(images, noise_factor=0.35):
    noisy = images + noise_factor * torch.randn_like(images)
    return torch.clamp(noisy, 0.0, 1.0)


# ==============================================================================
# 4. Ορισμός αρχιτεκτονικής Autoencoder (Encoder -> Latent Space -> Decoder)
# ==============================================================================
class DenoisingAutoencoder(nn.Module):
    def __init__(self, in_features=784, latent_dim=32):
        super().__init__()
        # Encoder: 784 -> 256 -> 64 -> latent_dim (συμπίεση ~24.5x όταν latent_dim=32)
        self.encoder = nn.Sequential(
            nn.Flatten(),
            nn.Linear(in_features, 256),
            nn.ReLU(),
            nn.Linear(256, 64),
            nn.ReLU(),
            nn.Linear(64, latent_dim),
        )

        # Decoder: latent_dim -> 64 -> 256 -> 784 (ανακατασκευή)
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, 64),
            nn.ReLU(),
            nn.Linear(64, 256),
            nn.ReLU(),
            nn.Linear(256, in_features),
            nn.Sigmoid(),  # Επιστρέφει τιμές pixel στο [0.0, 1.0]
        )

    def forward(self, x):
        z = self.encoder(x)
        x_recon = self.decoder(z)
        return x_recon.view(-1, 1, 28, 28)

latent_dim = 32
model = DenoisingAutoencoder(in_features=784, latent_dim=latent_dim).to(device)
total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
print(f"Latent dim: {latent_dim} (λόγος συμπίεσης: {784/latent_dim:.1f}x)")
print(f"Συνολικές εκπαιδεύσιμες παράμετροι: {total_params:,}")


# ==============================================================================
# 5. Συνάρτηση απώλειας (MSE), Optimizer (Adam) & Βρόχος Εκπαίδευσης
# ==============================================================================
criterion = nn.MSELoss()
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

epochs = 10
noise_factor = 0.35
train_losses, test_losses = [], []

t0 = time.perf_counter()
for epoch in range(1, epochs + 1):
    model.train()
    running_loss = 0.0
    for clean_imgs, _ in train_loader:  # Δεν χρησιμοποιούμε τα labels!
        clean_imgs = clean_imgs.to(device)
        noisy_imgs = add_noise(clean_imgs, noise_factor)

        optimizer.zero_grad()
        reconstructed = model(noisy_imgs)
        loss = criterion(reconstructed, clean_imgs)  # Στόχος: η καθαρή εικόνα
        loss.backward()
        optimizer.step()

        running_loss += loss.item() * clean_imgs.size(0)

    train_loss = running_loss / len(train_loader.dataset)
    train_losses.append(train_loss)

    model.eval()
    test_loss = 0.0
    with torch.no_grad():
        for clean_imgs, _ in test_loader:
            clean_imgs = clean_imgs.to(device)
            noisy_imgs = add_noise(clean_imgs, noise_factor)
            reconstructed = model(noisy_imgs)
            test_loss += criterion(reconstructed, clean_imgs).item() * clean_imgs.size(0)
    test_loss /= len(test_loader.dataset)
    test_losses.append(test_loss)

    print(f"Epoch {epoch:2d}/{epochs} | Train MSE: {train_loss:.5f} | Test MSE: {test_loss:.5f}")

print(f"\nΣυνολικός χρόνος εκπαίδευσης: {time.perf_counter() - t0:.2f} s")


# ==============================================================================
# 6. Οπτικοποίηση: Loss curve & Καθαρή vs Θορυβώδης vs Ανακατασκευασμένη εικόνα
# ==============================================================================
plt.figure(figsize=(6, 3.5))
plt.plot(range(1, epochs + 1), train_losses, marker="o", label="Train MSE")
plt.plot(range(1, epochs + 1), test_losses, marker="o", label="Test MSE")
plt.title("Reconstruction Loss (MSE)")
plt.xlabel("Epoch")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()
plt.show()

model.eval()
clean_batch, labels_batch = next(iter(test_loader))
noisy_batch = add_noise(clean_batch, noise_factor)
with torch.no_grad():
    recon_batch = model(noisy_batch.to(device)).cpu()

n_show = 8
fig, axes = plt.subplots(3, n_show, figsize=(12, 4.8))
for i in range(n_show):
    axes[0, i].imshow(clean_batch[i].squeeze(), cmap="gray")
    axes[0, i].axis("off")

    axes[1, i].imshow(noisy_batch[i].squeeze(), cmap="gray")
    axes[1, i].axis("off")

    axes[2, i].imshow(recon_batch[i].squeeze(), cmap="gray")
    axes[2, i].axis("off")

axes[0, 0].set_ylabel("Original", fontsize=10, rotation=0, labelpad=40, va="center")
axes[1, 0].set_ylabel("Noisy", fontsize=10, rotation=0, labelpad=40, va="center")
axes[2, 0].set_ylabel("Denoised", fontsize=10, rotation=0, labelpad=40, va="center")
plt.suptitle("Denoising Autoencoder στο MNIST")
plt.tight_layout()
plt.show()


# ==============================================================================
# 7. Εξερεύνηση του Latent Space: Γραμμική παρεμβολή (Interpolation) δύο ψηφίων
# ==============================================================================
with torch.no_grad():
    img_a = clean_batch[0:1].to(device)
    img_b = clean_batch[1:2].to(device)
    z_a = model.encoder(img_a)
    z_b = model.encoder(img_b)

    alphas = torch.linspace(0, 1, steps=8, device=device)
    fig, axes = plt.subplots(1, 8, figsize=(12, 2))
    for i, a in enumerate(alphas):
        z_interp = (1 - a) * z_a + a * z_b
        img_interp = model.decoder(z_interp).view(28, 28).cpu()
        axes[i].imshow(img_interp, cmap="gray")
        axes[i].set_title(f"α={a.item():.2f}", fontsize=8)
        axes[i].axis("off")

    plt.suptitle(f"Παρεμβολή στο Latent Space ({labels_batch[0].item()} -> {labels_batch[1].item()})")
    plt.tight_layout()
    plt.show()
