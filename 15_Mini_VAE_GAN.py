# -*- coding: utf-8 -*-
"""
15. VAE Decoder με GAN Loss (Mini-VAE-GAN)
Ενότητα σημειώσεων: 8.5

Σύγκριση απλού Convolutional VAE (MSE+KL) με υβριδικό VAE-GAN (L1+KL+PatchGAN Loss) στο Fashion-MNIST.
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
    print("Προσοχή: Τρέχεις σε CPU — χρησιμοποιώ 8.000 δείγματα & 5 epochs για ταχύτητα.")
    train_ds = Subset(train_full, range(8000))
    epochs = 5

train_loader = DataLoader(train_ds, batch_size=128, shuffle=True, drop_last=True)
test_loader = DataLoader(test_ds, batch_size=16, shuffle=True)


# ==============================================================================
# 3. Αρχιτεκτονική ConvVAE (Encoder -> μ, logσ² -> z -> Decoder) & Discriminator
# ==============================================================================
class ConvVAE(nn.Module):
    def __init__(self, latent_dim=16):
        super().__init__()
        self.latent_dim = latent_dim

        # Encoder: (1, 28, 28) -> (32, 14, 14) -> (64, 7, 7)
        self.encoder = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=4, stride=2, padding=1),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(32, 64, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(64),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Flatten()
        )
        self.fc_mu = nn.Linear(64 * 7 * 7, latent_dim)
        self.fc_logvar = nn.Linear(64 * 7 * 7, latent_dim)

        # Decoder: z (latent_dim) -> (64, 7, 7) -> (32, 14, 14) -> (1, 28, 28)
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, 64 * 7 * 7),
            nn.ReLU(inplace=True),
            nn.Unflatten(1, (64, 7, 7)),
            nn.ConvTranspose2d(64, 32, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(32, 1, kernel_size=4, stride=2, padding=1),
            nn.Tanh()
        )

    def encode(self, x):
        h = self.encoder(x)
        return self.fc_mu(h), self.fc_logvar(h)

    def reparameterize(self, mu, logvar):
        """Reparameterization trick: z = μ + σ * ε ώστε να περνάνε τα gradients."""
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std

    def decode(self, z):
        return self.decoder(z)

    def forward(self, x):
        mu, logvar = self.encode(x)
        z = self.reparameterize(mu, logvar)
        recon = self.decode(z)
        return recon, mu, logvar


class PatchDiscriminator(nn.Module):
    """Κρίνει αν η ανακατασκευή x̃ του Decoder είναι κοφτερή/πραγματική ή θολή/ψεύτικη."""
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=4, stride=2, padding=1),    # 14x14
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(32, 64, kernel_size=4, stride=2, padding=1),   # 7x7
            nn.BatchNorm2d(64),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(64, 128, kernel_size=3, stride=1, padding=1),  # 7x7
            nn.BatchNorm2d(128),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(128, 1, kernel_size=3, stride=1, padding=1)    # (B, 1, 7, 7)
        )

    def forward(self, x):
        return self.net(x)


def kl_divergence(mu, logvar):
    """Κρατάει τον Latent Space z ομαλά κοντά στην κανονική κατανομή N(0, 1)."""
    return -0.5 * torch.mean(1 + logvar - mu.pow(2) - logvar.exp())


# ==============================================================================
# 4. Εκπαίδευση (Α): Απλό VAE (μόνο MSE + KL -> τάση για θολούρα)
# ==============================================================================
LATENT_DIM = 16
BETA_KL = 0.005

plain_vae = ConvVAE(latent_dim=LATENT_DIM).to(device)
opt_plain = torch.optim.Adam(plain_vae.parameters(), lr=1e-3)

print("-" * 65)
print("Εκπαίδευση 1/2: Απλό VAE (MSE + KL, χωρίς Discriminator)")
t0 = time.perf_counter()

for epoch in range(1, epochs + 1):
    plain_vae.train()
    run_loss = 0.0
    for x, _ in train_loader:
        x = x.to(device)
        recon, mu, logvar = plain_vae(x)
        loss = F.mse_loss(recon, x) + BETA_KL * kl_divergence(mu, logvar)

        opt_plain.zero_grad()
        loss.backward()
        opt_plain.step()
        run_loss += loss.item()

    if epoch == 1 or epoch % 2 == 0 or epoch == epochs:
        print(f"  [Plain VAE] Epoch {epoch:2d}/{epochs} | Loss: {run_loss/len(train_loader):.4f}")

print(f"  Ολοκληρώθηκε σε {time.perf_counter() - t0:.1f} s")


# ==============================================================================
# 5. Εκπαίδευση (Β): VAE-GAN (L1 + KL + Adversarial Loss στον Decoder)
# ==============================================================================
vae_gan = ConvVAE(latent_dim=LATENT_DIM).to(device)
D = PatchDiscriminator().to(device)

bce_loss = nn.BCEWithLogitsLoss()
opt_vg = torch.optim.Adam(vae_gan.parameters(), lr=1e-3, betas=(0.5, 0.999))
opt_D = torch.optim.Adam(D.parameters(), lr=2e-4, betas=(0.5, 0.999))

LAMBDA_ADV = 0.02  # Βάρος του GAN loss (ενισχύει τις κοφτερές λεπτομέρειες)

print("-" * 65)
print("Εκπαίδευση 2/2: VAE-GAN (L1 + KL + PatchGAN Discriminator)")
t0 = time.perf_counter()

for epoch in range(1, epochs + 1):
    vae_gan.train()
    D.train()
    run_vg, run_d = 0.0, 0.0

    for x, _ in train_loader:
        x = x.to(device)
        recon, mu, logvar = vae_gan(x)

        # ----- (1) Εκπαίδευση Discriminator (Real vs Reconstructed) -----
        pred_real = D(x)
        pred_fake = D(recon.detach())

        loss_D = 0.5 * (
            bce_loss(pred_real, torch.full_like(pred_real, 0.9)) +
            bce_loss(pred_fake, torch.zeros_like(pred_fake))
        )

        opt_D.zero_grad()
        loss_D.backward()
        opt_D.step()

        # ----- (2) Εκπαίδευση VAE-GAN (L1 + KL + GAN Loss) -----
        pred_fake_for_g = D(recon)
        loss_rec = F.l1_loss(recon, x)
        loss_kl = kl_divergence(mu, logvar)
        loss_adv = bce_loss(pred_fake_for_g, torch.ones_like(pred_fake_for_g))

        loss_vg = loss_rec + BETA_KL * loss_kl + LAMBDA_ADV * loss_adv

        opt_vg.zero_grad()
        loss_vg.backward()
        opt_vg.step()

        run_vg += loss_vg.item()
        run_d += loss_D.item()

    if epoch == 1 or epoch % 2 == 0 or epoch == epochs:
        print(f"  [VAE-GAN]   Epoch {epoch:2d}/{epochs} | D Loss: {run_d/len(train_loader):.4f} | VAE-GAN Loss: {run_vg/len(train_loader):.4f}")

print(f"  Ολοκληρώθηκε σε {time.perf_counter() - t0:.1f} s")


# ==============================================================================
# 6. Μέτρηση Οξύτητας (Edge Sharpness) & Σύγκριση Ανακατασκευών
# ==============================================================================
def sharpness_score(imgs):
    """Μέσο μέγεθος κλίσης (ακμές): μεγαλύτερη τιμή = πιο κοφτερή εικόνα."""
    dx = (imgs[:, :, :, 1:] - imgs[:, :, :, :-1]).abs().mean()
    dy = (imgs[:, :, 1:, :] - imgs[:, :, :-1, :]).abs().mean()
    return (dx + dy).item()

plain_vae.eval()
vae_gan.eval()

test_imgs, _ = next(iter(test_loader))
test_imgs = test_imgs[:6].to(device)

with torch.no_grad():
    rec_plain, _, _ = plain_vae(test_imgs)
    rec_gan, _, _ = vae_gan(test_imgs)

print("-" * 65)
print(f"Οξύτητα Ακμών (Original):   {sharpness_score(test_imgs):.4f}")
print(f"Οξύτητα Ακμών (Απλό VAE):   {sharpness_score(rec_plain):.4f}")
print(f"Οξύτητα Ακμών (VAE-GAN):    {sharpness_score(rec_gan):.4f}  <-- πιο κοντά στην αρχική!")


def to_img(t):
    return (t.squeeze().cpu().numpy() * 0.5 + 0.5).clip(0, 1)

# Γράφημα 1: Original vs Απλό VAE vs VAE-GAN (6 άγνωστα δείγματα)
fig, axes = plt.subplots(3, 6, figsize=(11, 5.5))
row_labels = ["Original (28×28)", "Απλό VAE (MSE+KL)", "VAE-GAN (+GAN Loss)"]

for col in range(6):
    for row, batch in enumerate([test_imgs, rec_plain, rec_gan]):
        axes[row, col].imshow(to_img(batch[col]), cmap="gray")
        axes[row, col].set_xticks([])
        axes[row, col].set_yticks([])
        if col == 0:
            axes[row, col].set_ylabel(row_labels[row], fontsize=10, fontweight="bold")

plt.suptitle("Ανακατασκευή από Latent Space (16 αριθμοί -> 784 pixels)", fontsize=13)
plt.tight_layout()
plt.show()


# ==============================================================================
# 7. Παραγωγή Εντελώς Νέων Εικόνων από Τυχαίο Latent Vector z ~ N(0, 1)
#    (Ακριβώς ο ρόλος του VAE Decoder στο τέλος του Stable Diffusion!)
# ==============================================================================
with torch.no_grad():
    z_rand = torch.randn(6, LATENT_DIM, device=device)
    gen_plain = plain_vae.decode(z_rand)
    gen_gan = vae_gan.decode(z_rand)

fig, axes = plt.subplots(2, 6, figsize=(11, 3.8))
for col in range(6):
    axes[0, col].imshow(to_img(gen_plain[col]), cmap="gray")
    axes[1, col].imshow(to_img(gen_gan[col]), cmap="gray")
    for row in range(2):
        axes[row, col].set_xticks([])
        axes[row, col].set_yticks([])

axes[0, 0].set_ylabel("Απλό VAE\n(Decoder)", fontsize=10, fontweight="bold")
axes[1, 0].set_ylabel("VAE-GAN\n(Decoder)", fontsize=10, fontweight="bold")
plt.suptitle("Παραγωγή Νέων Δειγμάτων από Τυχαίο z ~ N(0, 1)", fontsize=13)
plt.tight_layout()
plt.show()
