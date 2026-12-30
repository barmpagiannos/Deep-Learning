# -*- coding: utf-8 -*-
"""
17. Transformers (Self-Attention, Q/K/V & mini-GPT)
Ενότητα σημειώσεων: 9

Character-level Decoder-only Transformer (mini-GPT) με Causal Multi-Head Self-Attention και heatmap βαρών προσοχής.
Πηγή: [] Deep Learning.ipynb ([]_deep_learning.py)
"""

# ==============================================================================
# 1. Εισαγωγή βιβλιοθηκών & έλεγχος hardware (CPU / T4 GPU)
# ==============================================================================
import time
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib.pyplot as plt

torch.manual_seed(42)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Active device:", device)
if device.type == "cuda":
    print("GPU:", torch.cuda.get_device_name(0))


# ==============================================================================
# 2. Κείμενο εκπαίδευσης & Character-level Tokenizer (χωρίς εξωτερικά downloads)
# ==============================================================================
text = """
deep learning uses neural networks to learn representations from data.
a perceptron learns a linear boundary using weights, bias, and gradients.
a multi-layer perceptron stacks linear layers with nonlinear activations.
a convolutional neural network learns spatial filters over images.
a recurrent neural network keeps a hidden state across time steps.
lstm and gru use gates to preserve long-term memory across sequences.
an autoencoder compresses input into a latent space and reconstructs it.
a generative adversarial network pits a generator against a discriminator.
a transformer replaces recurrence with parallel multi-head self-attention.
queries, keys, and values let every token attend to relevant past tokens.
positional embeddings tell the transformer the order of every token.
""" * 25  # Επανάληψη ώστε το μικρό μοντέλο να έχει αρκετά batches εκπαίδευσης

chars = sorted(list(set(text)))
vocab_size = len(chars)
stoi = {ch: i for i, ch in enumerate(chars)}  # χαρακτήρας -> αριθμός
itos = {i: ch for i, ch in enumerate(chars)}  # αριθμός -> χαρακτήρας

encode = lambda s: [stoi[c] for c in s]
decode = lambda ids: "".join([itos[i] for i in ids])

data = torch.tensor(encode(text), dtype=torch.long)
split_idx = int(0.9 * len(data))
train_data = data[:split_idx]
val_data = data[split_idx:]

print(f"Μήκος κειμένου: {len(data):,} χαρακτήρες | Μέγεθος λεξιλογίου: {vocab_size}")


# ==============================================================================
# 3. Υπερπαράμετροι & δημιουργία τυχαίων mini-batches
# ==============================================================================
block_size = 64     # Μέγιστο παράθυρο συμφραζομένων (context length)
batch_size = 32
d_model = 64        # Διάσταση embedding ανά token
n_heads = 4         # Πλήθος attention heads (d_model πρέπει να διαιρείται με n_heads)
n_layers = 2        # Πλήθος Transformer blocks
dropout = 0.1
max_steps = 800
eval_interval = 100
lr = 3e-3

def get_batch(split):
    src = train_data if split == "train" else val_data
    ix = torch.randint(len(src) - block_size - 1, (batch_size,))
    x = torch.stack([src[i : i + block_size] for i in ix])
    y = torch.stack([src[i + 1 : i + block_size + 1] for i in ix])  # μετατοπισμένο κατά 1
    return x.to(device), y.to(device)


# ==============================================================================
# 4. Self-Attention Head & Multi-Head Attention (με Causal Mask)
# ==============================================================================
class Head(nn.Module):
    """Ένα head από Causal Scaled Dot-Product Self-Attention."""
    def __init__(self, d_model, head_size, block_size, dropout):
        super().__init__()
        self.key   = nn.Linear(d_model, head_size, bias=False)
        self.query = nn.Linear(d_model, head_size, bias=False)
        self.value = nn.Linear(d_model, head_size, bias=False)
        # Κάτω τριγωνική μάσκα ώστε κάθε θέση να βλέπει ΜΟΝΟ το παρελθόν της
        self.register_buffer("tril", torch.tril(torch.ones(block_size, block_size)))
        self.dropout = nn.Dropout(dropout)
        self.last_attn = None  # κρατάμε τα βάρη για οπτικοποίηση

    def forward(self, x):
        B, T, C = x.shape
        k = self.key(x)                                      # [B, T, head_size]
        q = self.query(x)                                    # [B, T, head_size]
        v = self.value(x)                                    # [B, T, head_size]

        # Attention(Q, K, V) = softmax(Q @ K^T / sqrt(d_k)) @ V
        scores = q @ k.transpose(-2, -1) / math.sqrt(k.size(-1))
        scores = scores.masked_fill(self.tril[:T, :T] == 0, float("-inf"))
        weights = F.softmax(scores, dim=-1)
        self.last_attn = weights.detach()
        weights = self.dropout(weights)

        out = weights @ v                                    # [B, T, head_size]
        return out


class MultiHeadAttention(nn.Module):
    def __init__(self, d_model, n_heads, block_size, dropout):
        super().__init__()
        head_size = d_model // n_heads
        self.heads = nn.ModuleList([Head(d_model, head_size, block_size, dropout) for _ in range(n_heads)])
        self.proj = nn.Linear(d_model, d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        out = torch.cat([h(x) for h in self.heads], dim=-1)
        return self.dropout(self.proj(out))


# ==============================================================================
# 5. Feed-Forward Network & Transformer Block (Pre-LayerNorm + Residual)
# ==============================================================================
class FeedForward(nn.Module):
    def __init__(self, d_model, dropout):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_model, 4 * d_model),
            nn.GELU(),
            nn.Linear(4 * d_model, d_model),
            nn.Dropout(dropout),
        )

    def forward(self, x):
        return self.net(x)


class TransformerBlock(nn.Module):
    def __init__(self, d_model, n_heads, block_size, dropout):
        super().__init__()
        self.ln1 = nn.LayerNorm(d_model)
        self.attn = MultiHeadAttention(d_model, n_heads, block_size, dropout)
        self.ln2 = nn.LayerNorm(d_model)
        self.ffwd = FeedForward(d_model, dropout)

    def forward(self, x):
        # Residual connections (x = x + ...) σταθεροποιούν τη ροή των gradients
        x = x + self.attn(self.ln1(x))
        x = x + self.ffwd(self.ln2(x))
        return x


# ==============================================================================
# 6. Ορισμός mini-GPT (Decoder-only Transformer)
# ==============================================================================
class MiniGPT(nn.Module):
    def __init__(self, vocab_size, d_model, n_heads, n_layers, block_size, dropout):
        super().__init__()
        self.block_size = block_size
        self.token_emb = nn.Embedding(vocab_size, d_model)
        self.pos_emb = nn.Embedding(block_size, d_model)
        self.blocks = nn.Sequential(*[
            TransformerBlock(d_model, n_heads, block_size, dropout) for _ in range(n_layers)
        ])
        self.ln_f = nn.LayerNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size)

    def forward(self, idx, targets=None):
        B, T = idx.shape
        tok = self.token_emb(idx)                                       # [B, T, d_model]
        pos = self.pos_emb(torch.arange(T, device=idx.device))          # [T, d_model]
        x = tok + pos
        x = self.blocks(x)
        x = self.ln_f(x)
        logits = self.lm_head(x)                                        # [B, T, vocab_size]

        loss = None
        if targets is not None:
            B, T, V = logits.shape
            loss = F.cross_entropy(logits.view(B * T, V), targets.view(B * T))
        return logits, loss

    @torch.no_grad()
    def generate(self, idx, max_new_tokens=150):
        self.eval()
        for _ in range(max_new_tokens):
            idx_cond = idx[:, -self.block_size:]                        # κρατάμε τα τελευταία block_size
            logits, _ = self(idx_cond)
            probs = F.softmax(logits[:, -1, :], dim=-1)                 # πιθανότητες επόμενου χαρακτήρα
            next_id = torch.multinomial(probs, num_samples=1)
            idx = torch.cat((idx, next_id), dim=1)
        return idx

model = MiniGPT(vocab_size, d_model, n_heads, n_layers, block_size, dropout).to(device)
n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
print(f"mini-GPT εκπαιδεύσιμες παράμετροι: {n_params:,}")


# ==============================================================================
# 7. Βρόχος εκπαίδευσης (AdamW) & αξιολόγηση
# ==============================================================================
@torch.no_grad()
def estimate_loss(eval_iters=20):
    model.eval()
    out = {}
    for split in ("train", "val"):
        losses = torch.zeros(eval_iters)
        for k in range(eval_iters):
            xb, yb = get_batch(split)
            _, loss = model(xb, yb)
            losses[k] = loss.item()
        out[split] = losses.mean().item()
    model.train()
    return out

optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
history_steps, train_losses, val_losses = [], [], []

t0 = time.perf_counter()
for step in range(1, max_steps + 1):
    xb, yb = get_batch("train")
    _, loss = model(xb, yb)

    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

    if step == 1 or step % eval_interval == 0:
        est = estimate_loss()
        history_steps.append(step)
        train_losses.append(est["train"])
        val_losses.append(est["val"])
        print(f"Step {step:3d}/{max_steps} | Train Loss: {est['train']:.4f} | Val Loss: {est['val']:.4f}")

print(f"\nΣυνολικός χρόνος εκπαίδευσης: {time.perf_counter() - t0:.2f} s")


# ==============================================================================
# 8. Παραγωγή κειμένου από prompt & οπτικοποίηση Loss / Attention Heatmap
# ==============================================================================
prompt = "a transformer "
start_ids = torch.tensor([encode(prompt)], dtype=torch.long, device=device)
generated_ids = model.generate(start_ids, max_new_tokens=160)[0].tolist()
print("\n=== Παραγόμενο κείμενο ===")
print(decode(generated_ids))

# Οπτικοποίηση 1: Καμπύλες Loss & 2: Attention Heatmap του 1ου head
sample_str = "a transformer uses self-attention"
sample_ids = torch.tensor([encode(sample_str)], dtype=torch.long, device=device)
model.eval()
with torch.no_grad():
    _ = model(sample_ids)
attn_map = model.blocks[0].attn.heads[0].last_attn[0].cpu().numpy()

fig, axes = plt.subplots(1, 2, figsize=(13, 5))

axes[0].plot(history_steps, train_losses, marker="o", label="Train Loss")
axes[0].plot(history_steps, val_losses, marker="o", label="Val Loss")
axes[0].set_title("mini-GPT Cross-Entropy Loss")
axes[0].set_xlabel("Step")
axes[0].set_ylabel("Loss")
axes[0].legend()
axes[0].grid(alpha=0.3)

im = axes[1].imshow(attn_map, cmap="viridis")
axes[1].set_title("Causal Self-Attention (Block 1, Head 1)")
axes[1].set_xticks(range(len(sample_str)))
axes[1].set_yticks(range(len(sample_str)))
axes[1].set_xticklabels(list(sample_str), fontsize=7)
axes[1].set_yticklabels(list(sample_str), fontsize=7)
axes[1].set_xlabel("Key (ποιον κοιτάει)")
axes[1].set_ylabel("Query (τρέχων χαρακτήρας)")
fig.colorbar(im, ax=axes[1], fraction=0.046, pad=0.04)

plt.tight_layout()
plt.show()
