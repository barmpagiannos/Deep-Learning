# -*- coding: utf-8 -*-
"""
16. Δημιουργία Εικόνας από Θόρυβο (GAN Live Evolution)
Ενότητα σημειώσεων: 8.6

DCGAN με ζωντανή οπτικοποίηση της εξέλιξης παραγόμενων ψηφίων και της ετυμηγορίας του Discriminator ανά epoch.
Πηγή: [] Deep Learning.ipynb ([]_deep_learning.py)
"""

# ==============================================================================
# ΚΕΛΙ: GAN Live Evolution & Discriminator Judge (Από τον Θόρυβο στην Ετυμηγορία)
# ==============================================================================
import time
import torch
import torch.nn as nn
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


# ==============================================================================
# 1. Δεδομένα MNIST ([-1, 1]) & ρυθμίσεις για GPU / CPU
# ==============================================================================
transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.5,), (0.5,))
])

train_full = datasets.MNIST(root="./data", train=True, download=True, transform=transform)

if device.type == "cuda":
    train_ds = train_full
    epochs = 15
    snapshot_epochs = [1, 2, 4, 7, 11, 15]
else:
    print("CPU mode: χρησιμοποιώ 12.000 δείγματα & 12 epochs για γρήγορη εκτέλεση.")
    train_ds = Subset(train_full, range(12000))
    epochs = 12
    snapshot_epochs = [1, 2, 4, 6, 9, 12]

train_loader = DataLoader(train_ds, batch_size=128, shuffle=True, drop_last=True)


# ==============================================================================
# 2. Αρχιτεκτονική DCGAN (Generator από τυχαίο θόρυβο z + CNN Discriminator)
# ==============================================================================
Z_DIM = 100  # 100 τυχαίοι αριθμοί (10×10 θόρυβος) -> εικόνα 28×28

class DCGenerator(nn.Module):
    def __init__(self, z_dim=100):
        super().__init__()
        self.net = nn.Sequential(
            # (B, 100, 1, 1) -> (B, 256, 7, 7)
            nn.ConvTranspose2d(z_dim, 256, kernel_size=7, stride=1, padding=0, bias=False),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            # -> (B, 128, 14, 14)
            nn.ConvTranspose2d(256, 128, kernel_size=4, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            # -> (B, 1, 28, 28)
            nn.ConvTranspose2d(128, 1, kernel_size=4, stride=2, padding=1, bias=False),
            nn.Tanh()
        )

    def forward(self, z):
        return self.net(z)


class DCDiscriminator(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            # (B, 1, 28, 28) -> (B, 64, 14, 14)
            nn.Conv2d(1, 64, kernel_size=4, stride=2, padding=1, bias=False),
            nn.LeakyReLU(0.2, inplace=True),
            # -> (B, 128, 7, 7)
            nn.Conv2d(64, 128, kernel_size=4, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.LeakyReLU(0.2, inplace=True),
            # -> (B, 1, 1, 1)
            nn.Conv2d(128, 1, kernel_size=7, stride=1, padding=0, bias=False)
        )

    def forward(self, x):
        return self.net(x).view(-1)  # 1 ωμό logit ανά εικόνα


def init_weights(m):
    if isinstance(m, (nn.Conv2d, nn.ConvTranspose2d)):
        nn.init.normal_(m.weight.data, 0.0, 0.02)
    elif isinstance(m, nn.BatchNorm2d):
        nn.init.normal_(m.weight.data, 1.0, 0.02)
        nn.init.constant_(m.bias.data, 0.0)


G = DCGenerator(Z_DIM).to(device)
D = DCDiscriminator().to(device)
G.apply(init_weights)
D.apply(init_weights)

criterion = nn.BCEWithLogitsLoss()
opt_G = torch.optim.Adam(G.parameters(), lr=2e-4, betas=(0.5, 0.999))
opt_D = torch.optim.Adam(D.parameters(), lr=2e-4, betas=(0.5, 0.999))

# Κλειδώνουμε 4 σταθερά διανύσματα τυχαίου θορύβου για να βλέπουμε τις ΙΔΙΕΣ εικόνες να γεννιούνται
fixed_z = torch.randn(4, Z_DIM, 1, 1, device=device)
evolution_snapshots = []  # Αποθηκεύει την πορεία της 1ης εικόνας από την αρχή ως το τέλος


# ==============================================================================
# 3. Εκπαίδευση με ΖΩΝΤΑΝΗ σταδιακή εμφάνιση & ετυμηγορία Discriminator
# ==============================================================================
t0 = time.perf_counter()

for epoch in range(1, epochs + 1):
    G.train()
    D.train()
    run_d, run_g = 0.0, 0.0

    for real_imgs, _ in train_loader:
        real_imgs = real_imgs.to(device)
        b = real_imgs.size(0)

        # ----- (Α) Εκπαίδευση Discriminator -----
        z = torch.randn(b, Z_DIM, 1, 1, device=device)
        fake_imgs = G(z)

        pred_real = D(real_imgs)
        pred_fake = D(fake_imgs.detach())

        # Label smoothing (0.9) για πιο ισορροπημένο ανταγωνισμό G vs D
        loss_D = 0.5 * (
            criterion(pred_real, torch.full_like(pred_real, 0.9)) +
            criterion(pred_fake, torch.zeros_like(pred_fake))
        )

        opt_D.zero_grad()
        loss_D.backward()
        opt_D.step()

        # ----- (Β) Εκπαίδευση Generator -----
        pred_fake_for_g = D(fake_imgs)
        loss_G = criterion(pred_fake_for_g, torch.ones_like(pred_fake_for_g))

        opt_G.zero_grad()
        loss_G.backward()
        opt_G.step()

        run_d += loss_D.item()
        run_g += loss_G.item()

    # ----- Ζωντανή αξιολόγηση των 4 σταθερών δειγμάτων -----
    G.eval()
    D.eval()
    with torch.no_grad():
        gen_imgs = G(fixed_z)
        d_probs = torch.sigmoid(D(gen_imgs)).cpu().numpy()  # Πιθανότητα να είναι Αληθής
        gen_np = (gen_imgs.squeeze(1).cpu().numpy() * 0.5 + 0.5).clip(0, 1)

    if epoch in snapshot_epochs:
        evolution_snapshots.append((epoch, gen_np[0], float(d_probs[0])))

    # Ανανεώνουμε το γράφημα επί τόπου ώστε να φαίνεται η σταδιακή μεταμόρφωση
    clear_output(wait=True)
    fig, axes = plt.subplots(1, 4, figsize=(11, 3.2))
    for i, ax in enumerate(axes):
        prob = d_probs[i]
        is_real = prob >= 0.5
        verdict = "ΑΛΗΘΗΣ (Ξεγέλασε τον D!)" if is_real else "ΨΕΥΔΗΣ (Τον έπιασε ο D)"
        color = "#1e8449" if is_real else "#c0392b"

        ax.imshow(gen_np[i], cmap="gray", vmin=0, vmax=1)
        ax.set_title(f"Εικόνα #{i + 1}", fontsize=10, fontweight="bold")
        ax.set_xlabel(f"P(Real): {prob * 100:.1f}%\n{verdict}", color=color, fontsize=9, fontweight="bold")
        ax.set_xticks([])
        ax.set_yticks([])

    plt.suptitle(
        f"Ζωντανή Εξέλιξη — Epoch {epoch}/{epochs} | D Loss: {run_d/len(train_loader):.3f} | G Loss: {run_g/len(train_loader):.3f}",
        fontsize=11, fontweight="bold"
    )
    plt.tight_layout()
    plt.show()
    time.sleep(0.35)  # Μικρή παύση για να προλαβαίνεις να βλέπεις κάθε αλλαγή


# ==============================================================================
# 4. Τελικό «Φιλμ» Εξέλιξης: Από τον Καθαρό Θόρυβο στην Τελική Εικόνα & Ετυμηγορία
# ==============================================================================
print(f"\nΗ εκπαίδευση ολοκληρώθηκε σε {time.perf_counter() - t0:.1f} s!\n")

n_cols = len(evolution_snapshots) + 1
fig, axes = plt.subplots(1, n_cols, figsize=(2.3 * n_cols, 3.1))

# Πρώτο πλαίσιο: ο αρχικός εντελώς τυχαίος θόρυβος (fixed_z[0] ως 10×10)
noise_grid = fixed_z[0].view(10, 10).cpu().numpy()
axes[0].imshow(noise_grid, cmap="gray")
axes[0].set_title("Αρχικός Θόρυβος\n(z)", fontsize=9.5, fontweight="bold")
axes[0].set_xlabel("Είσοδος στον G", color="#555555", fontsize=8.5)
axes[0].set_xticks([])
axes[0].set_yticks([])

# Επόμενα πλαίσια: η σταδιακή διαμόρφωση της Εικόνας #1 μέχρι την τελική μορφή
for idx, (ep, img, prob) in enumerate(evolution_snapshots, start=1):
    is_real = prob >= 0.5
    verdict = "ΑΛΗΘΗΣ" if is_real else "ΨΕΥΔΗΣ"
    color = "#1e8449" if is_real else "#c0392b"

    axes[idx].imshow(img, cmap="gray", vmin=0, vmax=1)
    title = f"Τελική (Ep {ep})" if ep == epochs else f"Epoch {ep}"
    axes[idx].set_title(title, fontsize=9.5, fontweight="bold")
    axes[idx].set_xlabel(f"D: {verdict}\n({prob * 100:.1f}%)", color=color, fontsize=8.5, fontweight="bold")
    axes[idx].set_xticks([])
    axes[idx].set_yticks([])

plt.suptitle("Πορεία της Εικόνας #1: Από Τυχαίο Θόρυβο -> Τελική Εικόνα & Κρίση Discriminator", fontsize=12, fontweight="bold")
plt.tight_layout()
plt.show()

# Αναλυτική τελική ετυμηγορία στην κονσόλα για όλες τις 4 τελικές εικόνες
print("=" * 60)
print("ΤΕΛΙΚΗ ΕΤΥΜΗΓΟΡΙΑ DISCRIMINATOR (για τις 4 τελικές εικόνες):")
print("=" * 60)
for i, prob in enumerate(d_probs):
    verdict = "ΑΛΗΘΗΣ (ο Generator ξεγέλασε τον Discriminator!)" if prob >= 0.5 else "ΨΕΥΔΗΣ (ο Discriminator κατάλαβε το ψέμα)"
    print(f"  Εικόνα #{i + 1} | P(Real) = {prob * 100:5.1f}% -> {verdict}")
