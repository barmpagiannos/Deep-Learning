# 17. Transformers — Self-Attention, Q/K/V & mini-GPT

| Πεδίο | Πληροφορία |
|---|---|
| **Ενότητα σημειώσεων** | `9` — Αρχιτεκτονική Transformer (LLM από το Μηδέν) |
| **Αρχείο κώδικα** | [17_Transformers_MiniGPT.py](17_Transformers_MiniGPT.py) |
| **Dataset** | Ενσωματωμένο αγγλικό κείμενο Deep Learning (επαναλαμβανόμενο `× 25`, χωρίς downloads!) |
| **Hardware** | CPU / GPU (πολύ γρήγορη εκτέλεση) |
| **Βιβλιοθήκες** | `torch`, `matplotlib` |

---

## Στόχος

Υλοποίηση ενός πλήρους, κατανοητού **Decoder-only Transformer (`MiniGPT`)** σε επίπεδο χαρακτήρων (*character-level*) από το μηδέν σε PyTorch, με **Causal Multi-Head Self-Attention (Q/K/V)**, **Positional Embeddings**, **Pre-LayerNorm**, **Residual Connections**, **παραγωγή κειμένου** και **Attention Heatmap**.

## Θεωρία & Βασικές Έννοιες

- **Scaled Dot-Product Self-Attention**:
  $$\text{Attention}(Q, K, V) = \text{softmax}\!\left(\frac{Q K^T}{\sqrt{d_k}} + M\right) V$$
  όπου $M$ είναι κάτω τριγωνική μάσκα (`tril`) με $-\infty$ στο πάνω τρίγωνο ώστε κάθε χαρακτήρας να βλέπει **μόνο το παρελθόν του** (*causal masking*).
- **Multi-Head Attention**: 4 παράλληλα heads με `head_size = d_model // n_heads = 16`, συνενωμένα και προβαλλόμενα πίσω στο `d_model=64`.
- **Pre-LayerNorm + Residual**: `x = x + attn(ln1(x))` και `x = x + ffwd(ln2(x))` με `GELU` επέκταση `4 × d_model`.

## Αρχιτεκτονική `MiniGPT`

1. **Character Tokenizer**: `stoi` / `itos` (`encode` / `decode`), split 90% train / 10% val.
2. **Embeddings**: `token_emb(vocab_size, 64)` + `pos_emb(64, 64)`.
3. **`2 × TransformerBlock`**: `MultiHeadAttention (4 heads)` + `FeedForward (64→256→64, GELU)`.
4. **Έξοδος**: `ln_f` → `lm_head(64, vocab_size)` + `F.cross_entropy`.
5. **`generate()`**: αυτοπαλίνδρομη παραγωγή με `torch.multinomial(softmax(logits))` κρατώντας τα τελευταία `block_size` tokens.

## Κύριες Υπερπαράμετροι

| Παράμετρος | Τιμή | Σημασία |
|---|---|---|
| `block_size` | `64` | Μέγιστο παράθυρο συμφραζομένων (context length) |
| `batch_size` | `32` | Μέγεθος mini-batch |
| `d_model` / `n_heads` / `n_layers` | `64` / `4` / `2` | Διαστάσεις Transformer |
| `dropout` | `0.1` | Regularization σε attention & FFN |
| `max_steps` / `eval_interval` | `800` / `100` | Βήματα εκπαίδευσης (`AdamW`, `lr=3e-3`) |
| `prompt` | `"a transformer "` | Αρχικό κείμενο παραγωγής `160` χαρακτήρων |

## Τι Παράγει

- **Κονσόλα**: μήκος κειμένου & λεξιλόγιο, πλήθος παραμέτρων `mini-GPT`, Train/Val Loss ανά 100 steps, χρόνος και το **παραγόμενο κείμενο**.
- **Γράφημα (`1 × 2`)**: καμπύλες Train/Val Cross-Entropy Loss & **Causal Self-Attention Heatmap** (Block 1, Head 1) για τη φράση `"a transformer uses self-attention"`.

## Εκτέλεση & Απαιτήσεις

```bash
pip install torch matplotlib
python 17_Transformers_MiniGPT.py
```

## Προτάσεις Πειραματισμού

- Πρόσθεσε ένα **temperature** στη `generate()` (`logits[:, -1, :] / temperature`) για πιο δημιουργικό vs πιο προβλέψιμο κείμενο.
- Δοκίμασε `d_model=128`, `n_layers=4` σε μεγαλύτερο κείμενο (π.χ. έργο του Shakespeare ή ελληνικό κείμενο).

---

[← Προηγούμενο: 16. GAN Live Evolution](16_GAN_Live_Evolution.md) · [Ευρετήριο (README.md)](README.md) · [Επόμενο: 18. DDPM σε MNIST →](18_DDPM_MNIST.md)
