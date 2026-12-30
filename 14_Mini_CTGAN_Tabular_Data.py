# -*- coding: utf-8 -*-
"""
14. Συνθετικά Δεδομένα Πινάκων (Mini-CTGAN — Tabular Data)
Ενότητα σημειώσεων: 8.4

Mini-CTGAN (Conditional Tabular GAN) για παραγωγή συνθετικών τραπεζικών δεδομένων διατηρώντας κατανομές και συσχετίσεις.
Πηγή: [] Deep Learning.ipynb ([]_deep_learning.py)
"""

# ==============================================================================
# 1. Εισαγωγές & έλεγχος συσκευής (τρέχει πολύ γρήγορα και σε CPU!)
# ==============================================================================
import time
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
from sklearn.preprocessing import MinMaxScaler
import matplotlib.pyplot as plt

torch.manual_seed(42)
np.random.seed(42)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Active device:", device)


# ==============================================================================
# 2. Δημιουργία «πραγματικού» τραπεζικού πίνακα (3.000 πελάτες, 2 κατηγορίες)
# ==============================================================================
def make_real_bank_data(n_per_segment=1500):
    # Κατηγορία 0: Standard πελάτες
    age_0 = np.clip(np.random.normal(34, 8, n_per_segment), 19, 65)
    inc_0 = np.clip(18 + 0.45 * age_0 + np.random.normal(0, 6, n_per_segment), 15, 70)
    crd_0 = np.clip(540 + 1.8 * inc_0 + np.random.normal(0, 25, n_per_segment), 450, 750)
    lon_0 = np.clip(2 + 0.28 * inc_0 + np.random.normal(0, 2.5, n_per_segment), 2, 25)
    seg_0 = np.zeros(n_per_segment, dtype=int)

    # Κατηγορία 1: Premium πελάτες
    age_1 = np.clip(np.random.normal(46, 9, n_per_segment), 24, 70)
    inc_1 = np.clip(55 + 0.65 * age_1 + np.random.normal(0, 12, n_per_segment), 55, 160)
    crd_1 = np.clip(650 + 0.9 * inc_1 + np.random.normal(0, 20, n_per_segment), 650, 850)
    lon_1 = np.clip(8 + 0.35 * inc_1 + np.random.normal(0, 5.0, n_per_segment), 10, 70)
    seg_1 = np.ones(n_per_segment, dtype=int)

    df = pd.DataFrame({
        "Age":          np.concatenate([age_0, age_1]),
        "Income_k":     np.concatenate([inc_0, inc_1]),
        "Credit_Score": np.concatenate([crd_0, crd_1]),
        "Loan_k":       np.concatenate([lon_0, lon_1]),
        "Segment":      np.concatenate([seg_0, seg_1]),  # 0=Standard, 1=Premium
    })
    return df.sample(frac=1, random_state=42).reset_index(drop=True)

num_cols = ["Age", "Income_k", "Credit_Score", "Loan_k"]
df_real = make_real_bank_data(n_per_segment=1500)

print(f"Πραγματικός πίνακας: {df_real.shape[0]} γραμμές × {df_real.shape[1]} στήλες")
print(df_real.head(5).round(1))


# ==============================================================================
# 3. Κανονικοποίηση στο [-1, 1] (για Tanh έξοδο) & DataLoader
# ==============================================================================
scaler = MinMaxScaler(feature_range=(-1, 1))
X_scaled = scaler.fit_transform(df_real[num_cols].values)
C_cond = df_real[["Segment"]].values.astype(np.float32)

dataset = TensorDataset(
    torch.tensor(X_scaled, dtype=torch.float32),
    torch.tensor(C_cond, dtype=torch.float32)
)
train_loader = DataLoader(dataset, batch_size=64, shuffle=True, drop_last=True)


# ==============================================================================
# 4. Αρχιτεκτονική Mini-CTGAN (MLP Generator + MLP Discriminator)
# ==============================================================================
class TabularGenerator(nn.Module):
    """Παίρνει θόρυβο z + συνθήκη c (0 ή 1) και παράγει 1 συνθετική γραμμή (4 τιμές)."""
    def __init__(self, noise_dim=16, cond_dim=1, out_dim=4):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(noise_dim + cond_dim, 64),
            nn.LeakyReLU(0.2),
            nn.Linear(64, 64),
            nn.LeakyReLU(0.2),
            nn.Linear(64, out_dim),
            nn.Tanh()  # Τιμές αυστηρά στο [-1, 1] -> ρεαλιστικά όρια μετά το inverse_transform
        )

    def forward(self, z, c):
        return self.net(torch.cat([z, c], dim=1))


class TabularDiscriminator(nn.Module):
    """Παίρνει 1 γραμμή πίνακα (4 τιμές) + συνθήκη c και κρίνει Real/Fake."""
    def __init__(self, in_dim=4, cond_dim=1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim + cond_dim, 64),
            nn.LeakyReLU(0.2),
            nn.Dropout(0.1),
            nn.Linear(64, 64),
            nn.LeakyReLU(0.2),
            nn.Linear(64, 1)  # 1 logit για BCEWithLogitsLoss
        )

    def forward(self, x, c):
        return self.net(torch.cat([x, c], dim=1))


noise_dim = 16
G = TabularGenerator(noise_dim=noise_dim, cond_dim=1, out_dim=len(num_cols)).to(device)
D = TabularDiscriminator(in_dim=len(num_cols), cond_dim=1).to(device)

criterion = nn.BCEWithLogitsLoss()
opt_G = torch.optim.Adam(G.parameters(), lr=2e-4, betas=(0.5, 0.999))
opt_D = torch.optim.Adam(D.parameters(), lr=2e-4, betas=(0.5, 0.999))


# ==============================================================================
# 5. Βρόχος Εκπαίδευσης (με Label Smoothing 0.9 για σταθερότητα)
# ==============================================================================
epochs = 120
t0 = time.perf_counter()
print("-" * 65)

for epoch in range(1, epochs + 1):
    G.train()
    D.train()
    run_g, run_d = 0.0, 0.0

    for real_x, cond in train_loader:
        real_x, cond = real_x.to(device), cond.to(device)
        b = real_x.size(0)

        # ----- (Α) Εκπαίδευση Discriminator -----
        z = torch.randn(b, noise_dim, device=device)
        fake_x = G(z, cond)

        pred_real = D(real_x, cond)
        pred_fake = D(fake_x.detach(), cond)

        # Label smoothing (0.9 αντί για 1.0) αποτρέπει τον D από το να γίνει υπερβολικά αυστηρός
        loss_d_real = criterion(pred_real, torch.full_like(pred_real, 0.9))
        loss_d_fake = criterion(pred_fake, torch.zeros_like(pred_fake))
        loss_D = 0.5 * (loss_d_real + loss_d_fake)

        opt_D.zero_grad()
        loss_D.backward()
        opt_D.step()

        # ----- (Β) Εκπαίδευση Generator -----
        z = torch.randn(b, noise_dim, device=device)
        fake_x = G(z, cond)
        pred_fake_for_g = D(fake_x, cond)
        loss_G = criterion(pred_fake_for_g, torch.ones_like(pred_fake_for_g))

        opt_G.zero_grad()
        loss_G.backward()
        opt_G.step()

        run_g += loss_G.item()
        run_d += loss_D.item()

    if epoch == 1 or epoch % 30 == 0 or epoch == epochs:
        print(f"Epoch {epoch:3d}/{epochs} | D Loss: {run_d/len(train_loader):.4f} | G Loss: {run_g/len(train_loader):.4f}")

print(f"\nΧρόνος εκπαίδευσης: {time.perf_counter() - t0:.2f} s")


# ==============================================================================
# 6. Παραγωγή 3.000 Ανώνυμων Συνθετικών Πελατών (1.500 Standard + 1.500 Premium)
# ==============================================================================
G.eval()
with torch.no_grad():
    n_each = 1500
    c_gen = torch.cat([
        torch.zeros(n_each, 1, device=device),
        torch.ones(n_each, 1, device=device)
    ], dim=0)
    z_gen = torch.randn(n_each * 2, noise_dim, device=device)
    synth_scaled = G(z_gen, c_gen).cpu().numpy()

# Επαναφορά στις πραγματικές μονάδες (έτη, χιλιάδες €, credit score)
synth_vals = scaler.inverse_transform(synth_scaled)
df_synth = pd.DataFrame(synth_vals, columns=num_cols)
df_synth["Segment"] = c_gen.cpu().numpy().astype(int).ravel()

print("\nΔείγμα 5 συνθετικών πελατών (ανώνυμοι — δεν υπάρχουν στον αρχικό πίνακα):")
print(df_synth.sample(5, random_state=42).round(1))

# Σύγκριση Μέσου Όρου & Τυπικής Απόκλισης (Real vs Synthetic)
print("\nΣύγκριση Στατιστικών (Real vs Synthetic):")
stats = pd.DataFrame({
    "Real_Mean":  df_real[num_cols].mean(),
    "Synth_Mean": df_synth[num_cols].mean(),
    "Real_Std":   df_real[num_cols].std(),
    "Synth_Std":  df_synth[num_cols].std(),
}).round(2)
print(stats)


# ==============================================================================
# 7. Οπτικός Έλεγχος Ποιότητας: Κατανομές, Συσχετίσεις & Scatter Plot
# ==============================================================================
# (Α) Σύγκριση κατανομών ανά στήλη
fig, axes = plt.subplots(1, 4, figsize=(14, 3.2))
for ax, col in zip(axes, num_cols):
    ax.hist(df_real[col], bins=30, alpha=0.55, density=True, color="#2980b9", label="Real")
    ax.hist(df_synth[col], bins=30, alpha=0.55, density=True, color="#e67e22", label="Synthetic")
    ax.set_title(col, fontweight="bold")
    ax.legend(fontsize=8)
plt.suptitle("Κατανομές Χαρακτηριστικών: Πραγματικά vs Συνθετικά Δεδομένα", fontsize=12)
plt.tight_layout()
plt.show()

# (Β) Σύγκριση Πινάκων Συσχέτισης (Correlation Matrix)
corr_real = df_real[num_cols].corr().values
corr_synth = df_synth[num_cols].corr().values

fig, axes = plt.subplots(1, 2, figsize=(9.5, 4))
for ax, mat, title in zip(axes, [corr_real, corr_synth], ["Real Correlations", "Synthetic Correlations"]):
    im = ax.imshow(mat, cmap="coolwarm", vmin=-1, vmax=1)
    ax.set_xticks(range(len(num_cols)))
    ax.set_yticks(range(len(num_cols)))
    ax.set_xticklabels(num_cols, rotation=30, ha="right")
    ax.set_yticklabels(num_cols)
    ax.set_title(title, fontweight="bold")
    for i in range(len(num_cols)):
        for j in range(len(num_cols)):
            ax.text(j, i, f"{mat[i, j]:.2f}", ha="center", va="center", color="black", fontsize=9)
plt.suptitle("Διατήρηση Συσχετίσεων μεταξύ Στηλών", fontsize=12)
plt.tight_layout()
plt.show()

# (Γ) 2D Scatter: Income vs Loan ανά κατηγορία (Standard vs Premium)
fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2), sharex=True, sharey=True)
for ax, df_plot, title in zip(axes, [df_real, df_synth], ["Πραγματικοί Πελάτες", "Συνθετικοί Πελάτες (GAN)"]):
    for seg, color, lbl in [(0, "#3498db", "Standard"), (1, "#e74c3c", "Premium")]:
        sub = df_plot[df_plot["Segment"] == seg]
        ax.scatter(sub["Income_k"], sub["Loan_k"], s=10, alpha=0.45, color=color, label=lbl)
    ax.set_title(title, fontweight="bold")
    ax.set_xlabel("Εισόδημα (k€)")
    ax.set_ylabel("Δάνειο (k€)")
    ax.legend()
    ax.grid(alpha=0.25)
plt.suptitle("Σχέση Εισοδήματος–Δανείου ανά Κατηγορία Πελάτη", fontsize=12)
plt.tight_layout()
plt.show()
