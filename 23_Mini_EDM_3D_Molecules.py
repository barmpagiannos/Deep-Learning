# -*- coding: utf-8 -*-
"""
23. Σχεδιασμός Μορίων σε 3D (Mini-EDM — Equivariant Diffusion)
Ενότητα σημειώσεων: 10.5

E(3)-Equivariant Graph Neural Network (EGNN) με 3D Diffusion για παραγωγή μορίων μεθανίου (CH4) και έλεγχο γεωμετρίας.
Πηγή: [] Deep Learning.ipynb ([]_deep_learning.py)
"""

# ==============================================================================
# 1. Εισαγωγές & έλεγχος συσκευής (τρέχει πολύ γρήγορα και σε CPU!)
# ==============================================================================
import time
import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import TensorDataset, DataLoader
import matplotlib.pyplot as plt

torch.manual_seed(42)
np.random.seed(42)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Active device:", device)


# ==============================================================================
# 2. Συνθετικό Dataset 3D Μορίων Μεθανίου (CH4: 1 Carbon + 4 Hydrogens)
#    Πραγματική γεωμετρία: μήκος δεσμού C-H = 1.09 Å, γωνία H-C-H = 109.47°
# ==============================================================================
BOND_LEN = 1.09
N_ATOMS = 5  # [C, H, H, H, H]

# Κανονικό τετράεδρο γύρω από το (0, 0, 0)
base_methane = np.array([
    [ 0.0,  0.0,  0.0],   # 0: Άνθρακας (C)
    [ 1.0,  1.0,  1.0],   # 1: Υδρογόνο (H)
    [ 1.0, -1.0, -1.0],   # 2: Υδρογόνο (H)
    [-1.0,  1.0, -1.0],   # 3: Υδρογόνο (H)
    [-1.0, -1.0,  1.0],   # 4: Υδρογόνο (H)
], dtype=np.float32)
base_methane[1:] = base_methane[1:] / np.sqrt(3.0) * BOND_LEN

def random_rotation_matrix():
    """Τυχαίος πίνακας 3D περιστροφής R ∈ SO(3) με det(R) = +1."""
    A = np.random.randn(3, 3)
    Q, _ = np.linalg.qr(A)
    if np.linalg.det(Q) < 0:
        Q[:, 0] = -Q[:, 0]
    return Q.astype(np.float32)

def make_molecule_dataset(n_samples=3000):
    coords = []
    for _ in range(n_samples):
        R = random_rotation_matrix()
        mol = base_methane @ R.T
        # Μικρή θερμική δόνηση (~0.015 Å) για ρεαλισμό
        mol = mol + np.random.normal(0, 0.015, size=mol.shape).astype(np.float32)
        mol = mol - mol.mean(axis=0, keepdims=True)  # Κέντρο μάζας στο (0, 0, 0)
        coords.append(mol)
    return np.stack(coords)  # σχήμα: (n_samples, 5, 3)

X_np = make_molecule_dataset(n_samples=3000)
# Τύποι ατόμων για κάθε μόριο: 0 = C, 1 = H
atom_types_template = torch.tensor([0, 1, 1, 1, 1], dtype=torch.long)

train_ds = TensorDataset(torch.tensor(X_np, dtype=torch.float32))
train_loader = DataLoader(train_ds, batch_size=128, shuffle=True, drop_last=True)
print(f"Dataset: {X_np.shape[0]} 3D μόρια CH4 | Σχήμα: {X_np.shape} (δείγματα, άτομα, xyz)")


# ==============================================================================
# 3. Noise Schedule & Forward Diffusion στον Zero-CoM χώρο
# ==============================================================================
T = 150
betas = torch.linspace(1e-4, 0.06, T, device=device)
alphas = 1.0 - betas
alphas_cumprod = torch.cumprod(alphas, dim=0)
sqrt_alphas_cumprod = torch.sqrt(alphas_cumprod)
sqrt_one_minus_alphas_cumprod = torch.sqrt(1.0 - alphas_cumprod)

def zero_com(x):
    """Κρατάει το κέντρο μάζας κάθε μορίου (B, N, 3) στο (0, 0, 0)."""
    return x - x.mean(dim=1, keepdim=True)

def q_sample(x_0, t, noise=None):
    if noise is None:
        noise = zero_com(torch.randn_like(x_0))
    sqrt_ab = sqrt_alphas_cumprod[t].view(-1, 1, 1)
    sqrt_1mab = sqrt_one_minus_alphas_cumprod[t].view(-1, 1, 1)
    return sqrt_ab * x_0 + sqrt_1mab * noise


# ==============================================================================
# 4. Αρχιτεκτονική Mini-EDM (Equivariant Graph Neural Network — EGNN)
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


class EGNNLayer(nn.Module):
    """
    Ένα επίπεδο E(3)-Equivariant Graph Neural Network:
    - Υπολογίζει μηνύματα από τις αποστάσεις ||x_i - x_j||² (αμετάβλητες σε περιστροφή).
    - Μετακινεί κάθε άτομο κατά μήκος των σχετικών διανυσμάτων (x_i - x_j).
    """
    def __init__(self, hidden_dim):
        super().__init__()
        self.edge_mlp = nn.Sequential(
            nn.Linear(hidden_dim * 2 + 1, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
        )
        self.coord_mlp = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, 1),
        )
        # Μικρή αρχικοποίηση στο τελευταίο επίπεδο για σταθερή σύγκλιση
        nn.init.xavier_uniform_(self.coord_mlp[-1].weight, gain=0.01)
        nn.init.zeros_(self.coord_mlp[-1].bias)

        self.node_mlp = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )

    def forward(self, x, h):
        B, N, _ = x.shape

        # Σχετικά διανύσματα (x_i - x_j) & τετράγωνα αποστάσεων
        rel = x.unsqueeze(2) - x.unsqueeze(1)             # (B, N, N, 3)
        dist_sq = (rel ** 2).sum(dim=-1, keepdim=True)    # (B, N, N, 1)
        dist = torch.sqrt(dist_sq + 1e-8)

        # Μηνύματα μεταξύ κάθε ζεύγους ατόμων (i, j)
        h_i = h.unsqueeze(2).expand(-1, N, N, -1)
        h_j = h.unsqueeze(1).expand(-1, N, N, -1)
        edge_in = torch.cat([h_i, h_j, dist_sq], dim=-1)
        m_ij = self.edge_mlp(edge_in)

        # Μηδενισμός της διαγωνίου (ένα άτομο δεν στέλνει μήνυμα στον εαυτό του)
        eye_mask = (1.0 - torch.eye(N, device=x.device)).view(1, N, N, 1)
        m_ij = m_ij * eye_mask

        # Equivariant ενημέρωση 3D συντεταγμένων
        coord_weight = self.coord_mlp(m_ij) * eye_mask
        dx = (rel / (dist + 1.0) * coord_weight).sum(dim=2)  # (B, N, 3)
        x = x + dx

        # Ενημέρωση χαρακτηριστικών κόμβων
        m_i = m_ij.sum(dim=2)
        h = h + self.node_mlp(torch.cat([h, m_i], dim=-1))
        return x, h


class MiniEDM(nn.Module):
    def __init__(self, hidden_dim=64, n_layers=3):
        super().__init__()
        self.atom_emb = nn.Embedding(2, hidden_dim)  # 0=C, 1=H
        self.time_emb = nn.Sequential(
            SinusoidalPosEmb(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
        )
        self.layers = nn.ModuleList([EGNNLayer(hidden_dim) for _ in range(n_layers)])

    def forward(self, x, atom_types, t):
        x_in = x
        h = self.atom_emb(atom_types) + self.time_emb(t).unsqueeze(1)
        for layer in self.layers:
            x, h = layer(x, h)
        # Η προβλεπόμενη μετατόπιση (x - x_in) είναι ο εκτιμώμενος 3D θόρυβος
        return zero_com(x - x_in)


model = MiniEDM(hidden_dim=64, n_layers=3).to(device)
print(f"MiniEDM (EGNN) παράμετροι: {sum(p.numel() for p in model.parameters()):,}")


# ==============================================================================
# 5. Εκπαίδευση 3D Diffusion (πρόβλεψη του 3D θορύβου με MSE Loss)
# ==============================================================================
epochs = 60
optimizer = torch.optim.AdamW(model.parameters(), lr=2e-3)

t0 = time.perf_counter()
print("-" * 60)

for epoch in range(1, epochs + 1):
    model.train()
    running_loss = 0.0

    for (x_0,) in train_loader:
        x_0 = x_0.to(device)
        b = x_0.size(0)
        atoms = atom_types_template.unsqueeze(0).expand(b, -1).to(device)

        t = torch.randint(0, T, (b,), device=device, dtype=torch.long)
        noise = zero_com(torch.randn_like(x_0))
        x_t = q_sample(x_0, t, noise=noise)

        pred_noise = model(x_t, atoms, t)
        loss = F.mse_loss(pred_noise, noise)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        running_loss += loss.item()

    if epoch == 1 or epoch % 15 == 0 or epoch == epochs:
        print(f"Epoch {epoch:2d}/{epochs} | 3D Noise MSE Loss: {running_loss / len(train_loader):.4f}")

print(f"\nΟλοκληρώθηκε σε {time.perf_counter() - t0:.1f} s!")


# ==============================================================================
# 6. Reverse Diffusion: Παραγωγή Νέων 3D Μορίων από Τυχαίο Νέφος Ατόμων
# ==============================================================================
@torch.no_grad()
def sample_molecules(model, n_samples=64, save_steps=(149, 100, 60, 25, 0)):
    model.eval()
    x = zero_com(torch.randn(n_samples, N_ATOMS, 3, device=device))
    atoms = atom_types_template.unsqueeze(0).expand(n_samples, -1).to(device)
    snapshots = []

    for i in reversed(range(T)):
        t = torch.full((n_samples,), i, device=device, dtype=torch.long)
        pred_noise = model(x, atoms, t)

        beta_t = betas[i]
        alpha_t = alphas[i]
        sqrt_1mab = sqrt_one_minus_alphas_cumprod[i]

        mean = (1.0 / torch.sqrt(alpha_t)) * (x - (beta_t / sqrt_1mab) * pred_noise)
        if i > 0:
            z = zero_com(torch.randn_like(x))
            x = zero_com(mean + torch.sqrt(beta_t) * z)
        else:
            x = zero_com(mean)

        if i in save_steps:
            snapshots.append((i, x.cpu().numpy()))

    return x.cpu().numpy(), snapshots

gen_mols, snapshots = sample_molecules(model, n_samples=64)


# ==============================================================================
# 7. Ποσοτικός Έλεγχος Χημικής Γεωμετρίας (Μήκη Δεσμών & Γωνίες)
# ==============================================================================
def analyze_methane(mol):
    """Υπολογίζει τα 4 μήκη δεσμών C-H (Å) και τις 6 γωνίες H-C-H (μοίρες)."""
    c = mol[0]
    hs = mol[1:]
    vecs = hs - c
    lengths = np.linalg.norm(vecs, axis=1)

    angles = []
    for i in range(4):
        for j in range(i + 1, 4):
            cos_a = np.dot(vecs[i], vecs[j]) / (lengths[i] * lengths[j] + 1e-8)
            angles.append(np.degrees(np.arccos(np.clip(cos_a, -1.0, 1.0))))
    return lengths, np.array(angles)

all_lens = np.concatenate([analyze_methane(m)[0] for m in gen_mols])
all_angs = np.concatenate([analyze_methane(m)[1] for m in gen_mols])

print("-" * 60)
print(f"Πραγματικό CH4  -> Μήκος C-H: {BOND_LEN:.2f} Å   | Γωνία H-C-H: 109.47°")
print(f"Παραγόμενα (64) -> Μήκος C-H: {all_lens.mean():.2f} ± {all_lens.std():.2f} Å | "
      f"Γωνία H-C-H: {all_angs.mean():.1f} ± {all_angs.std():.1f}°")


# ==============================================================================
# 8. 3D Οπτικοποίηση: Από το Τυχαίο Νέφος στο Τετράεδρο CH4
# ==============================================================================
def plot_molecule_3d(ax, mol, title="", lim=1.6):
    # Σχεδίαση δεσμών όταν η απόσταση C-H είναι ρεαλιστική (< 1.45 Å)
    c = mol[0]
    for h in mol[1:]:
        if np.linalg.norm(h - c) < 1.45:
            ax.plot([c[0], h[0]], [c[1], h[1]], [c[2], h[2]], color="#444444", linewidth=2.5)

    # Άνθρακας (γκρι/μαύρος, μεγαλύτερος) & Υδρογόνα (γαλάζια)
    ax.scatter(c[0], c[1], c[2], s=260, c="#2c3e50", edgecolors="black", depthshade=False, label="C")
    ax.scatter(mol[1:, 0], mol[1:, 1], mol[1:, 2], s=140, c="#3498db", edgecolors="black", depthshade=False, label="H")

    ax.set_xlim(-lim, lim); ax.set_ylim(-lim, lim); ax.set_zlim(-lim, lim)
    ax.set_xticks([]); ax.set_yticks([]); ax.set_zticks([])
    ax.set_title(title, fontsize=9, fontweight="bold")

# Γράφημα Α: Εξέλιξη ενός μορίου από τον 3D θόρυβο (t=149) στο τελικό CH4 (t=0)
fig = plt.figure(figsize=(14, 3.2))
for idx, (st, mols_at_t) in enumerate(snapshots, 1):
    ax = fig.add_subplot(1, len(snapshots), idx, projection="3d")
    plot_molecule_3d(ax, mols_at_t[0], title=f"t = {st}")
plt.suptitle("Reverse 3D Diffusion: Αυτο-οργάνωση ατόμων από τυχαίο νέφος σε CH4", fontsize=12)
plt.tight_layout()
plt.show()

# Γράφημα Β: 4 διαφορετικά παραγόμενα 3D μόρια (σε διαφορετικούς προσανατολισμούς!)
fig = plt.figure(figsize=(13, 3.6))
for idx in range(4):
    ax = fig.add_subplot(1, 4, idx + 1, projection="3d")
    lens, angs = analyze_methane(gen_mols[idx])
    plot_molecule_3d(
        ax, gen_mols[idx],
        title=f"Μόριο #{idx+1}\nC-H: {lens.mean():.2f}Å | ∠: {angs.mean():.1f}°"
    )
plt.suptitle("4 Νέα 3D Μόρια Μεθανίου από Καθαρό Θόρυβο (Mini-EDM)", fontsize=12)
plt.tight_layout()
plt.show()
