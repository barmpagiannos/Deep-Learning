# -*- coding: utf-8 -*-
"""
20. Conditional DDPM με Classifier-Free Guidance (Fashion-MNIST)
Ενότητα σημειώσεων: 10.2

Conditional TinyUNet με label dropout (15%), Classifier-Free Guidance (CFG) και διαδραστική παραγωγή βάσει κλάσης.
Πηγή: [] Deep Learning.ipynb ([]_deep_learning.py)
"""

# ==============================================================================
# 1. Εισαγωγές, hardware & Fashion-MNIST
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

class_names = [
    "T-shirt/top", "Trouser", "Pullover", "Dress", "Coat",
    "Sandal", "Shirt", "Sneaker", "Bag", "Ankle boot"
]
NUM_CLASSES = 10
NULL_CLASS = 10  # Ειδικό token για "χωρίς κλάση" (Classifier-Free Guidance)

transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.5,), (0.5,))
])

train_ds = datasets.FashionMNIST(root="./data", train=True, download=True, transform=transform)
train_loader = DataLoader(train_ds, batch_size=128, shuffle=True, drop_last=True)


# ==============================================================================
# 2. Noise Schedule & Forward Diffusion
# ==============================================================================
T = 200
betas = torch.linspace(1e-4, 0.02, T, device=device)
alphas = 1.0 - betas
alphas_cumprod = torch.cumprod(alphas, dim=0)
sqrt_alphas_cumprod = torch.sqrt(alphas_cumprod)
sqrt_one_minus_alphas_cumprod = torch.sqrt(1.0 - alphas_cumprod)

def q_sample(x_0, t, noise=None):
    if noise is None:
        noise = torch.randn_like(x_0)
    sqrt_ab = sqrt_alphas_cumprod[t].view(-1, 1, 1, 1)
    sqrt_1mab = sqrt_one_minus_alphas_cumprod[t].view(-1, 1, 1, 1)
    return sqrt_ab * x_0 + sqrt_1mab * noise


# ==============================================================================
# 3. Conditional TinyUNet (δέχεται εικόνα x, βήμα t ΚΑΙ κλάση y)
# ==============================================================================
class SinusoidalPosEmb(nn.Module):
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
    def __init__(self, in_ch, out_ch, cond_dim):
        super().__init__()
        self.conv1 = nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1)
        self.gn1 = nn.GroupNorm(8, out_ch)
        self.conv2 = nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1)
        self.gn2 = nn.GroupNorm(8, out_ch)
        self.cond_mlp = nn.Linear(cond_dim, out_ch)

    def forward(self, x, cond):
        h = F.silu(self.gn1(self.conv1(x)))
        # Εδώ μπαίνει ταυτόχρονα η πληροφορία χρόνου (t) + κλάσης (y)
        h = h + self.cond_mlp(F.silu(cond)).unsqueeze(-1).unsqueeze(-1)
        h = F.silu(self.gn2(self.conv2(h)))
        return h


class ConditionalTinyUNet(nn.Module):
    def __init__(self, base_ch=64, time_dim=64, num_classes=10):
        super().__init__()
        self.time_emb = nn.Sequential(
            SinusoidalPosEmb(time_dim),
            nn.Linear(time_dim, time_dim),
            nn.SiLU(),
        )
        # Embedding κλάσης (+1 για το NULL_CLASS του Classifier-Free Guidance)
        self.label_emb = nn.Embedding(num_classes + 1, time_dim)

        # Encoder
        self.enc1 = ConvBlock(1, base_ch, time_dim)
        self.down1 = nn.Conv2d(base_ch, base_ch, kernel_size=4, stride=2, padding=1)
        self.enc2 = ConvBlock(base_ch, base_ch * 2, time_dim)
        self.down2 = nn.Conv2d(base_ch * 2, base_ch * 2, kernel_size=4, stride=2, padding=1)

        # Bottleneck
        self.mid = ConvBlock(base_ch * 2, base_ch * 2, time_dim)

        # Decoder με Skip Connections
        self.up1 = nn.ConvTranspose2d(base_ch * 2, base_ch * 2, kernel_size=4, stride=2, padding=1)
        self.dec1 = ConvBlock(base_ch * 4, base_ch, time_dim)
        self.up2 = nn.ConvTranspose2d(base_ch, base_ch, kernel_size=4, stride=2, padding=1)
        self.dec2 = ConvBlock(base_ch * 2, base_ch, time_dim)

        self.out = nn.Conv2d(base_ch, 1, kernel_size=1)

    def forward(self, x, t, y):
        # Συνδυασμός embedding χρόνου + embedding κλάσης
        cond = self.time_emb(t) + self.label_emb(y)

        e1 = self.enc1(x, cond)
        e2 = self.enc2(self.down1(e1), cond)
        m  = self.mid(self.down2(e2), cond)

        d1 = self.up1(m)
        d1 = self.dec1(torch.cat([d1, e2], dim=1), cond)
        d2 = self.up2(d1)
        d2 = self.dec2(torch.cat([d2, e1], dim=1), cond)

        return self.out(d2)

model = ConditionalTinyUNet(base_ch=64, time_dim=64, num_classes=NUM_CLASSES).to(device)
print(f"ConditionalTinyUNet παράμετροι: {sum(p.numel() for p in model.parameters()):,}")


# ==============================================================================
# 4. Εκπαίδευση με ετικέτες + 15% label dropout για Classifier-Free Guidance
# ==============================================================================
epochs = 15  # Σε T4 GPU ~2–3 λεπτά
optimizer = torch.optim.AdamW(model.parameters(), lr=2e-4)

t0 = time.perf_counter()
for epoch in range(1, epochs + 1):
    model.train()
    running_loss = 0.0

    for x_0, y in train_loader:
        x_0, y = x_0.to(device), y.to(device)
        b = x_0.size(0)

        t = torch.randint(0, T, (b,), device=device, dtype=torch.long)
        noise = torch.randn_like(x_0)
        x_t = q_sample(x_0, t, noise=noise)

        # 15% των φορών αντικαθιστούμε την κλάση με NULL_CLASS (κενό prompt)
        drop_mask = torch.rand(b, device=device) < 0.15
        y_in = torch.where(drop_mask, torch.full_like(y, NULL_CLASS), y)

        pred_noise = model(x_t, t, y_in)
        loss = F.mse_loss(pred_noise, noise)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        running_loss += loss.item()

    print(f"Epoch {epoch:2d}/{epochs} | Noise MSE Loss: {running_loss / len(train_loader):.4f}")

print(f"\nΟλοκληρώθηκε σε {time.perf_counter() - t0:.1f} s!")

# ==============================================================================
# 5. Reverse Diffusion με Classifier-Free Guidance (CFG)
# ==============================================================================
@torch.no_grad()
def sample_by_class(model, class_idx, n_samples=8, guidance_scale=3.0):
    model.eval()
    x = torch.randn(n_samples, 1, 28, 28, device=device)
    y_cond = torch.full((n_samples,), class_idx, device=device, dtype=torch.long)
    y_uncond = torch.full((n_samples,), NULL_CLASS, device=device, dtype=torch.long)

    for i in reversed(range(T)):
        t = torch.full((n_samples,), i, device=device, dtype=torch.long)

        # Δύο προβλέψεις: μία ΧΩΡΙΣ κλάση και μία ΜΕ την κλάση που ζήτησες
        noise_uncond = model(x, t, y_uncond)
        noise_cond = model(x, t, y_cond)

        # Classifier-Free Guidance: ενισχύουμε τη διαφορά προς τη ζητούμενη κλάση
        pred_noise = noise_uncond + guidance_scale * (noise_cond - noise_uncond)

        beta_t = betas[i]
        alpha_t = alphas[i]
        sqrt_one_minus_ab_t = sqrt_one_minus_alphas_cumprod[i]

        mean = (1.0 / torch.sqrt(alpha_t)) * (x - (beta_t / sqrt_one_minus_ab_t) * pred_noise)
        x = mean + torch.sqrt(beta_t) * torch.randn_like(x) if i > 0 else mean

    return x.clamp(-1, 1).cpu()


# Αντιστοίχιση συνηθισμένων λέξεων (ενικός/πληθυντικός) στις 10 κλάσεις
prompt_to_id = {
    "t-shirt": 0, "tshirt": 0, "top": 0, "t-shirt/top": 0,
    "trouser": 1, "trousers": 1, "pants": 1,
    "pullover": 2, "pullovers": 2, "sweater": 2,
    "dress": 3, "dresses": 3,
    "coat": 4, "coats": 4,
    "sandal": 5, "sandals": 5,
    "shirt": 6, "shirts": 6,
    "sneaker": 7, "sneakers": 7, "shoes": 7,
    "bag": 8, "bags": 8,
    "boot": 9, "boots": 9, "ankle boot": 9,
}

print("Διαθέσιμες επιλογές:")
for idx, name in enumerate(class_names):
    print(f"  {idx}: {name}")
print("Γράψε 'exit' για έξοδο.\n")

while True:
    user_prompt = input("Τι θέλεις να σχεδιάσω; (π.χ. sneakers, shirt, bag): ").strip().lower()
    if user_prompt in ("exit", "quit", "q"):
        print("Τέλος!")
        break

    if user_prompt.isdigit() and 0 <= int(user_prompt) < NUM_CLASSES:
        class_id = int(user_prompt)
    elif user_prompt in prompt_to_id:
        class_id = prompt_to_id[user_prompt]
    else:
        print("Δεν αναγνώρισα την κατηγορία. Δοκίμασε π.χ. sneakers, shirt, dress, bag, boot ή 0-9.\n")
        continue

    imgs = sample_by_class(model, class_idx=class_id, n_samples=8, guidance_scale=3.0)
    grid = make_grid(imgs, nrow=4, normalize=True, value_range=(-1, 1))

    plt.figure(figsize=(6, 3.2))
    plt.imshow(grid.permute(1, 2, 0).numpy())
    plt.title(f"Prompt: '{user_prompt}' -> {class_names[class_id]}")
    plt.axis("off")
    plt.tight_layout()
    plt.show()
