# -*- coding: utf-8 -*-
"""
24. Ρομποτική (Diffusion Policy — Αποφυγή Εμποδίου)
Ενότητα σημειώσεων: 10.6

Σύγκριση κλασικού MLP με Mini-Diffusion Policy σε πολυτροπικές τροχιές αποφυγής εμποδίου (πάνω/κάτω).
Πηγή: [] Deep Learning.ipynb ([]_deep_learning.py)
"""

# ==============================================================================
# 1. Εισαγωγές & έλεγχος συσκευής (τρέχει αστραπιαία και σε CPU!)
# ==============================================================================
import time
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
# 2. Παραδείγματα από «άνθρωπο οδηγό»: 4.000 διαδρομές γύρω από το εμπόδιο
#    - Κάθε διαδρομή έχει 16 σημεία (x, y) από την Αρχή έως τον Στόχο.
#    - Μισές φορές ο οδηγός πάει από ΠΑΝΩ, μισές από ΚΑΤΩ.
# ==============================================================================
N_STEPS = 16       # Πόσα σημεία (βήματα) έχει κάθε διαδρομή
OBSTACLE_R = 0.45  # Ακτίνα του κόκκινου εμποδίου στο κέντρο (0, 0)

def make_human_demos(n_samples=4000):
    conds = []  # Τι «βλέπει» το ρομπότ: [start_x, start_y, goal_x, goal_y]
    paths = []  # Η σωστή διαδρομή: 16 σημεία (x, y)

    s = np.linspace(0.0, 1.0, N_STEPS)  # 16 ομοιόμορφα βήματα από 0% έως 100%

    for _ in range(n_samples):
        start_x, start_y = -1.2, np.random.uniform(-0.25, 0.25)
        goal_x,  goal_y  =  1.2, np.random.uniform(-0.25, 0.25)

        # 50% πιθανότητα να περάσει από πάνω (+1), 50% από κάτω (-1)
        side = np.random.choice([-1.0, 1.0])
        mid_y = side * np.random.uniform(1.55, 1.85)

        # Απλή ομαλή καμπύλη από την Αρχή -> γύρω από το εμπόδιο -> στον Στόχο
        px = (1 - s)**2 * start_x + s**2 * goal_x
        py = (1 - s)**2 * start_y + 2 * (1 - s) * s * mid_y + s**2 * goal_y

        conds.append([start_x, start_y, goal_x, goal_y])
        paths.append(np.stack([px, py], axis=-1))  # σχήμα (16, 2)

    return np.array(conds, dtype=np.float32), np.array(paths, dtype=np.float32)

conds_np, paths_np = make_human_demos(n_samples=4000)

# Ισιώνουμε κάθε διαδρομή (16, 2) σε 32 αριθμούς για να μπαίνει εύκολα σε nn.Linear
PATH_DIM = N_STEPS * 2  # 32
dataset = TensorDataset(
    torch.tensor(conds_np),
    torch.tensor(paths_np.reshape(-1, PATH_DIM))
)
train_loader = DataLoader(dataset, batch_size=128, shuffle=True, drop_last=True)

print(f"Δημιουργήθηκαν {len(conds_np)} ασφαλείς διαδρομές ({N_STEPS} σημεία η καθεμία).")


# ==============================================================================
# 3. Μοντέλο Α: Κλασικό MLP (προσπαθεί να μαντέψει τη διαδρομή με τη μία)
# ==============================================================================
class ClassicMLPPolicy(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(4, 128),        # Είσοδος: [start_x, start_y, goal_x, goal_y]
            nn.ReLU(),
            nn.Linear(128, 128),
            nn.ReLU(),
            nn.Linear(128, PATH_DIM)  # Έξοδος: 32 αριθμοί (16 σημεία x, y)
        )

    def forward(self, cond):
        return self.net(cond)

mlp_model = ClassicMLPPolicy().to(device)
opt_mlp = torch.optim.Adam(mlp_model.parameters(), lr=1e-3)

print("\n--- Εκπαίδευση 1/2: Κλασικό MLP ---")
t0 = time.perf_counter()
for epoch in range(1, 51):
    mlp_model.train()
    for cond, path in train_loader:
        cond, path = cond.to(device), path.to(device)
        loss = F.mse_loss(mlp_model(cond), path)

        opt_mlp.zero_grad()
        loss.backward()
        opt_mlp.step()
print(f"Ολοκληρώθηκε σε {time.perf_counter() - t0:.1f} s (Τελικό Loss: {loss.item():.4f})")


# ==============================================================================
# 4. Μοντέλο Β: Mini-Diffusion Policy (καθαρίζει μια θορυβώδη διαδρομή βήμα-βήμα)
# ==============================================================================
T = 100  # 100 μικρά βήματα θορύβου/καθαρισμού
betas = torch.linspace(1e-4, 0.12, T, device=device)
alphas = 1.0 - betas
alphas_cumprod = torch.cumprod(alphas, dim=0)
sqrt_ab = torch.sqrt(alphas_cumprod)
sqrt_1mab = torch.sqrt(1.0 - alphas_cumprod)

def add_noise(clean_path, t, noise):
    """Προσθέτει θόρυβο στη διαδρομή ανάλογα με το βήμα t."""
    return sqrt_ab[t].view(-1, 1) * clean_path + sqrt_1mab[t].view(-1, 1) * noise


class MiniDiffusionPolicy(nn.Module):
    """
    Δέχεται:
      1) τη θορυβώδη διαδρομή (32 αριθμοί)
      2) την Αρχή & τον Στόχο (4 αριθμοί)
      3) το βήμα θορύβου t (0 έως 99)
    Και προβλέπει ποιος θόρυβος πρέπει να αφαιρεθεί.
    """
    def __init__(self):
        super().__init__()
        self.time_emb = nn.Embedding(T, 32)  # Κωδικοποίηση του βήματος t
        self.net = nn.Sequential(
            nn.Linear(PATH_DIM + 4 + 32, 256),
            nn.SiLU(),
            nn.Linear(256, 256),
            nn.SiLU(),
            nn.Linear(256, 256),
            nn.SiLU(),
            nn.Linear(256, PATH_DIM)
        )

    def forward(self, noisy_path, cond, t):
        t_vec = self.time_emb(t)
        x = torch.cat([noisy_path, cond, t_vec], dim=1)
        return self.net(x)

diff_model = MiniDiffusionPolicy().to(device)
opt_diff = torch.optim.AdamW(diff_model.parameters(), lr=1e-3)

print("\n--- Εκπαίδευση 2/2: Mini-Diffusion Policy ---")
t0 = time.perf_counter()
for epoch in range(1, 101):
    diff_model.train()
    running_loss = 0.0
    for cond, clean_path in train_loader:
        cond, clean_path = cond.to(device), clean_path.to(device)
        b = clean_path.size(0)

        t = torch.randint(0, T, (b,), device=device, dtype=torch.long)
        noise = torch.randn_like(clean_path)
        noisy_path = add_noise(clean_path, t, noise)

        pred_noise = diff_model(noisy_path, cond, t)
        loss = F.mse_loss(pred_noise, noise)

        opt_diff.zero_grad()
        loss.backward()
        opt_diff.step()
        running_loss += loss.item()

    if epoch == 1 or epoch % 25 == 0:
        print(f"  Epoch {epoch:3d}/100 | Noise Loss: {running_loss / len(train_loader):.4f}")
print(f"Ολοκληρώθηκε σε {time.perf_counter() - t0:.1f} s!")


# ==============================================================================
# 5. Παραγωγή διαδρομής από τυχαίο θόρυβο (Reverse Diffusion)
# ==============================================================================
@torch.no_grad()
def plan_with_diffusion(model, cond_batch, save_steps=(99, 65, 35, 15, 0)):
    model.eval()
    n = cond_batch.size(0)
    # Ξεκινάμε από μια εντελώς τυχαία «μουτζούρα» σημείων
    x = torch.randn(n, PATH_DIM, device=device)
    snapshots = []

    for i in reversed(range(T)):
        t = torch.full((n,), i, device=device, dtype=torch.long)
        pred_noise = model(x, cond_batch, t)

        # Αφαιρούμε σιγά-σιγά τον προβλεπόμενο θόρυβο
        mean = (1.0 / torch.sqrt(alphas[i])) * (x - (betas[i] / sqrt_1mab[i]) * pred_noise)
        x = mean + torch.sqrt(betas[i]) * torch.randn_like(x) if i > 0 else mean

        if i in save_steps:
            snapshots.append((i, x.view(n, N_STEPS, 2).cpu().numpy()))

    return x.view(n, N_STEPS, 2).cpu().numpy(), snapshots


# ==============================================================================
# 6. Έλεγχος Ασφαλείας σε 100 δοκιμές: Πόσες φορές τράκαρε το κάθε μοντέλο;
# ==============================================================================
def count_collisions(paths_arr):
    """Ελέγχει αν οποιοδήποτε σημείο της διαδρομής μπήκε μέσα στο κόκκινο εμπόδιο."""
    dist_from_center = np.linalg.norm(paths_arr, axis=-1)  # απόσταση από (0, 0)
    crashed = (dist_from_center < OBSTACLE_R).any(axis=1)
    return crashed.mean() * 100.0

test_conds_np, _ = make_human_demos(n_samples=100)
test_conds = torch.tensor(test_conds_np, device=device)

mlp_model.eval()
with torch.no_grad():
    mlp_test_paths = mlp_model(test_conds).view(-1, N_STEPS, 2).cpu().numpy()

diff_test_paths, _ = plan_with_diffusion(diff_model, test_conds)

# Μετράμε πόσες διαδρομές του Diffusion πήγαν από πάνω και πόσες από κάτω
mid_y_vals = diff_test_paths[:, N_STEPS // 2, 1]
went_up = (mid_y_vals > 0).sum()
went_down = (mid_y_vals <= 0).sum()

print("\n" + "=" * 62)
print(f"Ποσοστό συγκρούσεων (Κλασικό MLP):       {count_collisions(mlp_test_paths):5.1f}%  <-- πέφτει πάνω!")
print(f"Ποσοστό συγκρούσεων (Diffusion Policy):  {count_collisions(diff_test_paths):5.1f}%  <-- το αποφεύγει!")
print(f"Επιλογές Diffusion (σε 100 δοκιμές):     {went_up} από πάνω | {went_down} από κάτω")
print("=" * 62)


# ==============================================================================
# 7. Οπτικοποίηση Α: Πώς «χτενίζεται» μια τυχαία μουτζούρα σε καθαρή διαδρομή
# ==============================================================================
def draw_scene(ax, title):
    ax.add_patch(plt.Circle((0, 0), OBSTACLE_R, color="#e74c3c", alpha=0.85, zorder=3))
    ax.scatter([-1.2], [0.0], color="#27ae60", s=90, zorder=5, label="Αρχή")
    ax.scatter([1.2],  [0.0], color="#f39c12", s=130, marker="*", zorder=5, label="Στόχος")
    ax.set_xlim(-1.6, 1.6)
    ax.set_ylim(-1.4, 1.4)
    ax.set_aspect("equal")
    ax.grid(alpha=0.25)
    ax.set_title(title, fontsize=10, fontweight="bold")

# Δοκιμάζουμε 12 φορές την ΙΔΙΑ ακριβώς Αρχή (-1.2, 0) και τον ΙΔΙΟ Στόχο (1.2, 0)
fixed_cond = torch.tensor([[-1.2, 0.0, 1.2, 0.0]], device=device).repeat(12, 1)
diff_fixed_paths, snaps = plan_with_diffusion(diff_model, fixed_cond)

with torch.no_grad():
    mlp_fixed_path = mlp_model(fixed_cond[:1]).view(N_STEPS, 2).cpu().numpy()

fig, axes = plt.subplots(1, len(snaps), figsize=(14, 3.0))
for ax, (st, p_at_t) in zip(axes, snaps):
    draw_scene(ax, f"Βήμα t = {st}")
    ax.plot(p_at_t[0, :, 0], p_at_t[0, :, 1], "o-", color="#2980b9", markersize=4, linewidth=1.8)
plt.suptitle("Πώς το Diffusion Policy μετατρέπει τον θόρυβο σε καθαρή τροχιά ρομπότ", fontsize=12)
plt.tight_layout()
plt.show()


# ==============================================================================
# 8. Οπτικοποίηση Β: Η μεγάλη σύγκριση (Άνθρωπος vs MLP vs Diffusion Policy)
# ==============================================================================
fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.3))

# Πίνακας 1: Παραδείγματα ανθρώπου
draw_scene(axes[0], "1. Δεδομένα Ανθρώπου\n(μισά πάνω, μισά κάτω)")
for i in range(24):
    axes[0].plot(paths_np[i, :, 0], paths_np[i, :, 1], color="#7f8c8d", alpha=0.45, linewidth=1.5)
axes[0].legend(loc="upper right", fontsize=8)

# Πίνακας 2: Κλασικό MLP
draw_scene(axes[1], "2. Κλασικό MLP\n(βγάζει τον μέσο όρο -> ΣΥΓΚΡΟΥΣΗ!)")
axes[1].plot(mlp_fixed_path[:, 0], mlp_fixed_path[:, 1], "o-", color="#c0392b", linewidth=3, markersize=5)

# Πίνακας 3: Diffusion Policy (12 διαφορετικές δοκιμές από την ίδια Αρχή!)
draw_scene(axes[2], "3. Diffusion Policy\n(12 ασφαλείς διαδρομές: πάνω & κάτω)")
for i in range(12):
    color = "#2980b9" if diff_fixed_paths[i, N_STEPS // 2, 1] > 0 else "#8e44ad"
    axes[2].plot(diff_fixed_paths[i, :, 0], diff_fixed_paths[i, :, 1], "o-", color=color, alpha=0.75, linewidth=1.8, markersize=3)

plt.tight_layout()
plt.show()
