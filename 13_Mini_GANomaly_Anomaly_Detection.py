# -*- coding: utf-8 -*-
"""
13. Ανίχνευση Ανωμαλιών με GAN (Mini-GANomaly)
Ενότητα σημειώσεων: 8.3

Mini-GANomaly εκπαιδευμένο μόνο σε Sneakers (Fashion-MNIST) για ανίχνευση ανωμαλιών και υπολογισμό ROC-AUC.
Πηγή: [] Deep Learning.ipynb ([]_deep_learning.py)
"""

# ==============================================================================
# 1. Εισαγωγές & έλεγχος συσκευής
# ==============================================================================
import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms
from sklearn.metrics import roc_auc_score
import matplotlib.pyplot as plt

torch.manual_seed(42)
np.random.seed(42)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Active device:", device)
if device.type == "cuda":
    print("GPU:", torch.cuda.get_device_name(0))

class_names = [
    "T-shirt/top", "Trouser", "Pullover", "Dress", "Coat",
    "Sandal", "Shirt", "Sneaker", "Bag", "Ankle boot"
]
NORMAL_CLASS = 7  # Η «κανονική» κλάση μας: μόνο Sneakers


# ==============================================================================
# 2. Φόρτωση Fashion-MNIST: Εκπαίδευση ΜΟΝΟ σε κανονικά Sneakers!
# ==============================================================================
transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.5,), (0.5,))  # [0, 1] -> [-1, 1]
])

train_full = datasets.FashionMNIST(root="./data", train=True, download=True, transform=transform)
test_full = datasets.FashionMNIST(root="./data", train=False, download=True, transform=transform)

# Κρατάμε ΜΟΝΟ τα 6.000 κανονικά Sneakers για την εκπαίδευση
normal_train_idx = [i for i, y in enumerate(train_full.targets) if y == NORMAL_CLASS]
train_normal_ds = Subset(train_full, normal_train_idx)

# Στο Test Set χωρίζουμε: 1.000 κανονικά Sneakers vs 1.000 ξένα αντικείμενα (ανωμαλίες)
normal_test_idx = [i for i, y in enumerate(test_full.targets) if y == NORMAL_CLASS]
anom_test_idx = [i for i, y in enumerate(test_full.targets) if y != NORMAL_CLASS][:1000]

train_loader = DataLoader(train_normal_ds, batch_size=128, shuffle=True, drop_last=True)
test_normal_loader = DataLoader(Subset(test_full, normal_test_idx), batch_size=128, shuffle=False)
test_anom_loader = DataLoader(Subset(test_full, anom_test_idx), batch_size=128, shuffle=False)

epochs = 15 if device.type == "cuda" else 8
print(f"Εκπαίδευση σε {len(train_normal_ds)} κανονικά δείγματα ({class_names[NORMAL_CLASS]}) για {epochs} epochs.")


# ==============================================================================
# 3. Αρχιτεκτονική Mini-GANomaly (Encoder -> z -> Decoder -> x_hat -> Encoder2 -> z_hat + D)
# ==============================================================================
class Encoder(nn.Module):
    """Συμπιέζει εικόνα (1, 28, 28) σε διάνυσμα z μεγέθους latent_dim."""
    def __init__(self, latent_dim=32):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=4, stride=2, padding=1),   # -> (32, 14, 14)
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(32, 64, kernel_size=4, stride=2, padding=1),  # -> (64,  7,  7)
            nn.BatchNorm2d(64),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Flatten(),
            nn.Linear(64 * 7 * 7, latent_dim)
        )

    def forward(self, x):
        return self.net(x)


class Decoder(nn.Module):
    """Ανακατασκευάζει εικόνα (1, 28, 28) από το διάνυσμα z."""
    def __init__(self, latent_dim=32):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(latent_dim, 64 * 7 * 7),
            nn.ReLU(inplace=True),
            nn.Unflatten(1, (64, 7, 7)),
            nn.ConvTranspose2d(64, 32, kernel_size=4, stride=2, padding=1),  # -> (32, 14, 14)
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(32, 1, kernel_size=4, stride=2, padding=1),   # -> ( 1, 28, 28)
            nn.Tanh()
        )

    def forward(self, z):
        return self.net(z)


class MiniGANomalyGenerator(nn.Module):
    def __init__(self, latent_dim=32):
        super().__init__()
        self.enc1 = Encoder(latent_dim)  # x -> z
        self.dec = Decoder(latent_dim)   # z -> x_hat
        self.enc2 = Encoder(latent_dim)  # x_hat -> z_hat

    def forward(self, x):
        z = self.enc1(x)
        x_hat = self.dec(z)
        z_hat = self.enc2(x_hat)
        return x_hat, z, z_hat


class FeatureDiscriminator(nn.Module):
    """Επιστρέφει τόσο το Real/Fake logit όσο και τα ενδιάμεσα features f(x)."""
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=4, stride=2, padding=1),    # 14x14
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(32, 64, kernel_size=4, stride=2, padding=1),   # 7x7
            nn.BatchNorm2d(64),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(64, 128, kernel_size=4, stride=2, padding=1),  # 3x3
            nn.BatchNorm2d(128),
            nn.LeakyReLU(0.2, inplace=True),
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten()                                             # -> (B, 128)
        )
        self.classifier = nn.Linear(128, 1)

    def forward(self, x):
        feat = self.features(x)
        logit = self.classifier(feat)
        return logit, feat


G = MiniGANomalyGenerator(latent_dim=32).to(device)
D = FeatureDiscriminator().to(device)

bce_loss = nn.BCEWithLogitsLoss()
l1_loss = nn.L1Loss()
mse_loss = nn.MSELoss()

opt_G = torch.optim.Adam(G.parameters(), lr=5e-4, betas=(0.5, 0.999))
opt_D = torch.optim.Adam(D.parameters(), lr=5e-4, betas=(0.5, 0.999))


# ==============================================================================
# 4. Βρόχος Εκπαίδευσης (L_con + L_enc + L_adv)
# ==============================================================================
t0 = time.perf_counter()
print("-" * 65)

for epoch in range(1, epochs + 1):
    G.train()
    D.train()
    run_g, run_d = 0.0, 0.0

    for x, _ in train_loader:
        x = x.to(device)

        # ----- (Α) Εκπαίδευση Discriminator (Real vs Fake) -----
        x_hat, z, z_hat = G(x)

        logit_real, _ = D(x)
        logit_fake, _ = D(x_hat.detach())

        loss_D = 0.5 * (
            bce_loss(logit_real, torch.ones_like(logit_real)) +
            bce_loss(logit_fake, torch.zeros_like(logit_fake))
        )

        opt_D.zero_grad()
        loss_D.backward()
        opt_D.step()

        # ----- (Β) Εκπαίδευση Generator (L_con, L_enc, L_adv) -----
        _, feat_real = D(x)
        _, feat_fake = D(x_hat)

        loss_con = l1_loss(x_hat, x)                 # ||x - x_hat||_1
        loss_enc = mse_loss(z_hat, z)                # ||z - z_hat||_2
        loss_adv = mse_loss(feat_fake, feat_real.detach())  # ||f(x) - f(x_hat)||_2

        loss_G = 50.0 * loss_con + 1.0 * loss_enc + 1.0 * loss_adv

        opt_G.zero_grad()
        loss_G.backward()
        opt_G.step()

        run_g += loss_G.item()
        run_d += loss_D.item()

    if epoch == 1 or epoch % 3 == 0 or epoch == epochs:
        print(f"Epoch {epoch:2d}/{epochs} | D Loss: {run_d/len(train_loader):.4f} | G Loss: {run_g/len(train_loader):.4f}")

print(f"\nΧρόνος εκπαίδευσης: {time.perf_counter() - t0:.1f} s")


# ==============================================================================
# 5. Υπολογισμός Anomaly Score & Αξιολόγηση ROC-AUC (Κανονικά vs Ξένα Αντικείμενα)
# ==============================================================================
@torch.no_grad()
def compute_scores(loader):
    G.eval()
    scores = []
    for x, _ in loader:
        x = x.to(device)
        x_hat, z, z_hat = G(x)
        rec_err = (x - x_hat).abs().mean(dim=(1, 2, 3))
        lat_err = (z - z_hat).pow(2).mean(dim=1)
        score = rec_err + 0.1 * lat_err
        scores.append(score.cpu().numpy())
    return np.concatenate(scores)

normal_scores = compute_scores(test_normal_loader)
anom_scores = compute_scores(test_anom_loader)

# Κατώφλι απόφασης: το 95ο εκατοστημόριο των κανονικών δειγμάτων
threshold = np.percentile(normal_scores, 95)

y_true = np.concatenate([np.zeros(len(normal_scores)), np.ones(len(anom_scores))])
y_scores = np.concatenate([normal_scores, anom_scores])
auc = roc_auc_score(y_true, y_scores)

print("-" * 65)
print(f"Μέσο Anomaly Score (Κανονικά Sneakers): {normal_scores.mean():.4f}")
print(f"Μέσο Anomaly Score (Ανωμαλίες / Άλλα):  {anom_scores.mean():.4f}")
print(f"ROC-AUC Score: {auc:.4f}  (1.0 = τέλειος διαχωρισμός)")

# Ιστόγραμμα διαχωρισμού των δύο κατανομών
plt.figure(figsize=(7.5, 4))
plt.hist(normal_scores, bins=35, alpha=0.65, color="#2ecc71", label="Κανονικά (Sneakers)")
plt.hist(anom_scores, bins=35, alpha=0.65, color="#e74c3c", label="Ανωμαλίες (Άλλα ρούχα/τσάντες)")
plt.axvline(threshold, color="black", linestyle="--", linewidth=2, label=f"Κατώφλι (95%): {threshold:.3f}")
plt.xlabel("Anomaly Score")
plt.ylabel("Πλήθος εικόνων")
plt.title(f"Διαχωρισμός Κανονικών vs Ανωμαλιών (ROC-AUC = {auc:.3f})")
plt.legend()
plt.tight_layout()
plt.show()


# ==============================================================================
# 6. Οπτική Επίδειξη: Κανονικά, Ξένα Αντικείμενα & Ελαττωματικά Sneakers (με Heatmap)
# ==============================================================================
def add_defect(img_tensor):
    """Προσθέτει μια τεχνητή «ζημιά/κηλίδα» 7x7 πάνω σε ένα κανονικό Sneaker."""
    defective = img_tensor.clone()
    defective[:, 10:17, 11:18] = 1.0  # Λευκή κηλίδα/ελάττωμα
    return defective

# Επιλέγουμε 2 κανονικά Sneakers, 2 ελαττωματικά Sneakers και 2 ξένα αντικείμενα
s1, _ = test_full[normal_test_idx[0]]
s2, _ = test_full[normal_test_idx[1]]
d1 = add_defect(test_full[normal_test_idx[2]][0])
d2 = add_defect(test_full[normal_test_idx[3]][0])
a1, a1_lbl = test_full[anom_test_idx[0]]
a2, a2_lbl = test_full[anom_test_idx[5]]

demo_imgs = torch.stack([s1, s2, d1, d2, a1, a2]).to(device)
demo_names = [
    "Κανονικό Sneaker",
    "Κανονικό Sneaker",
    "Ελαττωματικό Sneaker",
    "Ελαττωματικό Sneaker",
    f"Ξένο ({class_names[a1_lbl]})",
    f"Ξένο ({class_names[a2_lbl]})",
]

G.eval()
with torch.no_grad():
    recons, z, z_hat = G(demo_imgs)
    err_maps = (demo_imgs - recons).abs()
    demo_scores = (err_maps.mean(dim=(1, 2, 3)) + 0.1 * (z - z_hat).pow(2).mean(dim=1)).cpu().numpy()

fig, axes = plt.subplots(6, 3, figsize=(8, 13))
col_titles = ["Είσοδος (x)", "Ανακατασκευή (x̂)", "Χάρτης Σφάλματος |x - x̂|"]

for row in range(6):
    inp = (demo_imgs[row].squeeze().cpu().numpy() * 0.5 + 0.5).clip(0, 1)
    rec = (recons[row].squeeze().cpu().numpy() * 0.5 + 0.5).clip(0, 1)
    emap = err_maps[row].squeeze().cpu().numpy()

    is_anom = demo_scores[row] > threshold
    status = "ANOMALY" if is_anom else "NORMAL"
    color = "red" if is_anom else "green"

    axes[row, 0].imshow(inp, cmap="gray")
    axes[row, 0].set_ylabel(demo_names[row], fontsize=9, fontweight="bold")
    axes[row, 1].imshow(rec, cmap="gray")
    axes[row, 2].imshow(emap, cmap="hot", vmin=0, vmax=1.2)
    axes[row, 2].set_xlabel(f"Score: {demo_scores[row]:.3f} -> {status}", color=color, fontsize=9, fontweight="bold")

    for col in range(3):
        if row == 0:
            axes[row, col].set_title(col_titles[col], fontsize=10, fontweight="bold")
        axes[row, col].set_xticks([])
        axes[row, col].set_yticks([])

plt.suptitle("Mini-GANomaly: Εντοπισμός Ξένων Αντικειμένων & Τοπικών Ελαττωμάτων", fontsize=12, y=0.995)
plt.tight_layout()
plt.show()
