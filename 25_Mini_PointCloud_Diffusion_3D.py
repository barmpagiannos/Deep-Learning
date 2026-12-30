# -*- coding: utf-8 -*-
"""
25. Παραγωγή 3D Μοντέλων (Mini-PointCloud-Diffusion)
Ενότητα σημειώσεων: 10.7

Conditional 3D Point-Cloud Diffusion για σφαίρα, τόρο, κύβο, κώνο και διαδραστική μίξη (morphing) σχημάτων.
Πηγή: [] Deep Learning.ipynb ([]_deep_learning.py)
"""

# ==============================================================================
# 1. Εισαγωγές & έλεγχος συσκευής (τρέχει γρήγορα και σε CPU!)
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

SHAPE_NAMES = ["Sphere (Σφαίρα)", "Torus (Ντόνατ)", "Cube (Κύβος)", "Cone (Κώνος)"]


# ==============================================================================
# 2. Δημιουργία Dataset από 4 3D σχήματα (Point Clouds των 256 σημείων)
# ==============================================================================
def sample_sphere(n_points):
    pts = np.random.randn(n_points, 3)
    pts = pts / (np.linalg.norm(pts, axis=1, keepdims=True) + 1e-8)
    return pts.astype(np.float32)

def sample_torus(n_points, R=0.85, r=0.32):
    u = np.random.uniform(0, 2 * np.pi, n_points)
    v = np.random.uniform(0, 2 * np.pi, n_points)
    x = (R + r * np.cos(v)) * np.cos(u)
    y = (R + r * np.cos(v)) * np.sin(u)
    z = r * np.sin(v)
    return np.stack([x, y, z], axis=-1).astype(np.float32)

def sample_cube(n_points, half=0.75):
    pts = np.random.uniform(-half, half, size=(n_points, 3))
    faces = np.random.randint(0, 6, size=n_points)
    for f in range(6):
        mask = (faces == f)
        axis = f // 2
        sign = 1.0 if (f % 2 == 0) else -1.0
        pts[mask, axis] = sign * half
    return pts.astype(np.float32)

def sample_cone(n_points, R=0.90, H=1.60):
    n_side = int(n_points * 0.72)
    n_base = n_points - n_side

    # Πλαϊνή επιφάνεια (ομοιόμορφη κατανομή σημείων)
    s = np.sqrt(np.random.uniform(0, 1, n_side))
    theta = np.random.uniform(0, 2 * np.pi, n_side)
    z_side = (H / 2.0) - s * H
    r_side = s * R
    side_pts = np.stack([r_side * np.cos(theta), r_side * np.sin(theta), z_side], axis=-1)

    # Κυκλική βάση
    rb = R * np.sqrt(np.random.uniform(0, 1, n_base))
    tb = np.random.uniform(0, 2 * np.pi, n_base)
    base_pts = np.stack([rb * np.cos(tb), rb * np.sin(tb), np.full(n_base, -H / 2.0)], axis=-1)

    return np.concatenate([side_pts, base_pts], axis=0).astype(np.float32)

generators = [sample_sphere, sample_torus, sample_cube, sample_cone]

N_TRAIN_POINTS = 256
N_PER_CLASS = 300

all_clouds, all_labels = [], []
for cls_id, gen_fn in enumerate(generators):
    for _ in range(N_PER_CLASS):
        all_clouds.append(gen_fn(N_TRAIN_POINTS))
        all_labels.append(cls_id)

X_np = np.stack(all_clouds)                       # (1200, 256, 3)
y_np = np.array(all_labels, dtype=np.int64)       # (1200,)

dataset = TensorDataset(torch.tensor(X_np), torch.tensor(y_np))
train_loader = DataLoader(dataset, batch_size=32, shuffle=True, drop_last=True)
print(f"Dataset: {X_np.shape[0]} 3D μοντέλα × {N_TRAIN_POINTS} σημεία (xyz)")


# ==============================================================================
# 3. Noise Schedule & Forward Diffusion σε 3D σημεία
# ==============================================================================
T = 150
betas = torch.linspace(1e-4, 0.08, T, device=device)
alphas = 1.0 - betas
alphas_cumprod = torch.cumprod(alphas, dim=0)
sqrt_ab = torch.sqrt(alphas_cumprod)
sqrt_1mab = torch.sqrt(1.0 - alphas_cumprod)

def q_sample(x_0, t, noise=None):
    if noise is None:
        noise = torch.randn_like(x_0)
    return sqrt_ab[t].view(-1, 1, 1) * x_0 + sqrt_1mab[t].view(-1, 1, 1) * noise


# ==============================================================================
# 4. Μοντέλο Conditional 3D Point-Cloud Diffusion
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


class PointBlock(nn.Module):
    """Προσαρμόζει κάθε 3D σημείο με βάση το βήμα θορύβου t και το ζητούμενο σχήμα."""
    def __init__(self, hidden_dim, cond_dim):
        super().__init__()
        self.fc = nn.Linear(hidden_dim, hidden_dim)
        self.cond_scale = nn.Linear(cond_dim, hidden_dim)
        self.cond_shift = nn.Linear(cond_dim, hidden_dim)

    def forward(self, h, cond):
        scale = self.cond_scale(cond).unsqueeze(1)
        shift = self.cond_shift(cond).unsqueeze(1)
        return h + F.silu(self.fc(h) * (1.0 + scale) + shift)


class MiniPointCloudDiffusion(nn.Module):
    def __init__(self, num_classes=4, hidden_dim=128, cond_dim=64):
        super().__init__()
        self.time_emb = nn.Sequential(
            SinusoidalPosEmb(cond_dim),
            nn.Linear(cond_dim, cond_dim),
            nn.SiLU(),
        )
        self.shape_emb = nn.Embedding(num_classes, cond_dim)

        self.in_proj = nn.Linear(3, hidden_dim)
        self.blocks = nn.ModuleList([PointBlock(hidden_dim, cond_dim) for _ in range(3)])
        self.out_proj = nn.Linear(hidden_dim, 3)

    def forward(self, x, t, y=None, shape_vec=None):
        if shape_vec is None:
            shape_vec = self.shape_emb(y)
        cond = self.time_emb(t) + shape_vec

        h = F.silu(self.in_proj(x))
        for block in self.blocks:
            h = block(h, cond)
        return self.out_proj(h)


model = MiniPointCloudDiffusion(num_classes=4, hidden_dim=128, cond_dim=64).to(device)
print(f"MiniPointCloudDiffusion παράμετροι: {sum(p.numel() for p in model.parameters()):,}")


# ==============================================================================
# 5. Εκπαίδευση (πρόβλεψη του 3D θορύβου με MSE Loss)
# ==============================================================================
epochs = 80 if device.type == "cuda" else 45
optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)

t0 = time.perf_counter()
print("-" * 60)

for epoch in range(1, epochs + 1):
    model.train()
    running_loss = 0.0

    for x_0, y in train_loader:
        x_0, y = x_0.to(device), y.to(device)
        b = x_0.size(0)

        t = torch.randint(0, T, (b,), device=device, dtype=torch.long)
        noise = torch.randn_like(x_0)
        x_t = q_sample(x_0, t, noise=noise)

        pred_noise = model(x_t, t, y=y)
        loss = F.mse_loss(pred_noise, noise)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        running_loss += loss.item()

    if epoch == 1 or epoch % 15 == 0 or epoch == epochs:
        print(f"Epoch {epoch:2d}/{epochs} | 3D Noise MSE Loss: {running_loss / len(train_loader):.4f}")

print(f"\nΟλοκληρώθηκε σε {time.perf_counter() - t0:.1f} s!")


# ==============================================================================
# 6. Reverse Diffusion: Παραγωγή Νέων 3D Σχημάτων (με 600 σημεία!)
# ==============================================================================
@torch.no_grad()
def generate_3d_shape(model, class_idx=None, shape_vec=None, n_points=600, save_steps=(149, 100, 60, 25, 0)):
    model.eval()
    x = torch.randn(1, n_points, 3, device=device)

    if shape_vec is None:
        y = torch.tensor([class_idx], device=device, dtype=torch.long)
        shape_vec = model.shape_emb(y)

    snapshots = []
    for i in reversed(range(T)):
        t = torch.full((1,), i, device=device, dtype=torch.long)
        pred_noise = model(x, t, shape_vec=shape_vec)

        mean = (1.0 / torch.sqrt(alphas[i])) * (x - (betas[i] / sqrt_1mab[i]) * pred_noise)
        x = mean + torch.sqrt(betas[i]) * torch.randn_like(x) if i > 0 else mean

        if i in save_steps:
            snapshots.append((i, x[0].cpu().numpy()))

    return x[0].cpu().numpy(), snapshots


# ==============================================================================
# 7. Οπτικοποίηση Α: Πώς «σμιλεύεται» ένα 3D Ντόνατ από καθαρό θόρυβο
#    Οπτικοποίηση Β: Όλα τα 4 νέα 3D σχήματα δίπλα-δίπλα
# ==============================================================================
def plot_cloud(ax, pts, title="", lim=1.3):
    ax.scatter(pts[:, 0], pts[:, 1], pts[:, 2], c=pts[:, 2], cmap="viridis", s=10, alpha=0.85)
    ax.set_xlim(-lim, lim); ax.set_ylim(-lim, lim); ax.set_zlim(-lim, lim)
    ax.set_box_aspect([1, 1, 1])
    ax.set_xticks([]); ax.set_yticks([]); ax.set_zticks([])
    ax.set_title(title, fontsize=10, fontweight="bold")

# Γράφημα Α: Reverse Diffusion για το Ντόνατ (class_idx = 1)
_, torus_snaps = generate_3d_shape(model, class_idx=1, n_points=600)

fig = plt.figure(figsize=(14, 3.2))
for idx, (st, pts) in enumerate(torus_snaps, 1):
    ax = fig.add_subplot(1, len(torus_snaps), idx, projection="3d")
    plot_cloud(ax, pts, title=f"t = {st}")
plt.suptitle("Reverse 3D Diffusion: Από τυχαίο νέφος σε 3D Ντόνατ (600 σημεία)", fontsize=12)
plt.tight_layout()
plt.show()

# Γράφημα Β: Παραγωγή και των 4 3D σχημάτων από καθαρό θόρυβο
fig = plt.figure(figsize=(14, 3.8))
for cls_id, name in enumerate(SHAPE_NAMES):
    pts, _ = generate_3d_shape(model, class_idx=cls_id, n_points=600)
    ax = fig.add_subplot(1, 4, cls_id + 1, projection="3d")
    plot_cloud(ax, pts, title=name)
plt.suptitle("4 Νέα 3D Μοντέλα από Καθαρό Θόρυβο (Mini-PointCloud-Diffusion)", fontsize=12)
plt.tight_layout()
plt.show()

# ==============================================================================
# 8. Interactive 3D Generator (με υποστήριξη για μίξη 2 σχημάτων, π.χ. sphere+cube)
# ==============================================================================
name_to_id = {
    "sphere": 0, "ball": 0, "σφαιρα": 0,
    "torus": 1, "donut": 1, "ντονατ": 1,
    "cube": 2, "box": 2, "κυβος": 2,
    "cone": 3, "κωνος": 3,
}

print("Διαθέσιμα 3D σχήματα: sphere, torus (ή donut), cube, cone")
print("Tip: Μπορείς να γράψεις και συνδυασμό δύο σχημάτων, π.χ. 'sphere+cube' ή 'torus+cone'!")
print("Γράψε 'exit' για έξοδο.\n")

while True:
    raw = input("Τι 3D σχήμα θέλεις να φτιάξω; ").strip().lower()
    if raw in ("exit", "quit", "q"):
        print("Τέλος!")
        break

    parts = [p.strip() for p in raw.split("+") if p.strip()]
    if not parts or any(p not in name_to_id for p in parts):
        print("Δοκίμασε: sphere, torus, cube, cone (ή συνδυασμό όπως sphere+cube).\n")
        continue

    # Υπολογισμός του embedding (ένα σχήμα ή μέσος όρος πολλών για morphing)
    ids = torch.tensor([name_to_id[p] for p in parts], device=device, dtype=torch.long)
    with torch.no_grad():
        mixed_vec = model.shape_emb(ids).mean(dim=0, keepdim=True)

    pts, _ = generate_3d_shape(model, shape_vec=mixed_vec, n_points=800)

    fig = plt.figure(figsize=(5, 5))
    ax = fig.add_subplot(1, 1, 1, projection="3d")
    plot_cloud(ax, pts, title=f"3D Prompt: '{raw}' (800 σημεία)")
    plt.tight_layout()
    plt.show()
