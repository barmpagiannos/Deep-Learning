# 20. Conditional DDPM με Classifier-Free Guidance (CFG)

| Πεδίο | Πληροφορία |
|---|---|
| **Ενότητα σημειώσεων** | `10.2` — Καθοδηγούμενη Παραγωγή (Class-Conditional Diffusion) |
| **Αρχείο κώδικα** | [20_Conditional_DDPM_CFG.py](20_Conditional_DDPM_CFG.py) |
| **Dataset** | `Fashion-MNIST` (10 κλάσεις + `NULL_CLASS = 10`) |
| **Hardware** | Συνιστάται GPU (T4 / CUDA, ~2–3 λεπτά) |
| **Βιβλιοθήκες** | `torch`, `torchvision`, `matplotlib` |

---

## Στόχος

Προσθήκη **ελέγχου βάσει κλάσης (prompt)** στο Fashion-MNIST DDPM μέσω **Label Embedding** και **Classifier-Free Guidance (CFG)**, με **διαδραστικό βρόχο (`input()`)** όπου πληκτρολογείς τι είδος ρούχου/παπουτσιού θέλεις να σχεδιαστεί (π.χ. `sneakers`, `shirt`, `bag`, `dress`, `boot` ή `0–9`).

> *Σημείωση: Στο αρχικό αρχείο `[]_deep_learning.py` αυτό το κελί ακολουθεί χωρίς ξεχωριστή επικεφαλίδα markdown, οπότε διαχωρίστηκε ως αυτόνομο πρόγραμμα.*

## Θεωρία & Βασικές Έννοιες

- **Label Embedding + `NULL_CLASS`**: ο `ConditionalTinyUNet` έχει `nn.Embedding(11, time_dim)` (`0–9` για τις κλάσεις και `10` για «χωρίς κλάση»). Το conditioning είναι `cond = self.time_emb(t) + self.label_emb(y)`.
- **Label Dropout (15%)**: στην εκπαίδευση, το 15% των ετικετών αντικαθίσταται με `NULL_CLASS` ώστε το ίδιο δίκτυο να μάθει και **conditional** και **unconditional** πρόβλεψη θορύβου.
- **Classifier-Free Guidance (CFG)** κατά το sampling:
  $$\hat{\varepsilon} = \varepsilon_{\text{uncond}} + s \cdot (\varepsilon_{\text{cond}} - \varepsilon_{\text{uncond}})$$
  με `guidance_scale` $s = 3.0$.

## Αρχιτεκτονική & Ροή Εκτέλεσης

1. **Εισαγωγές & Fashion-MNIST** (`NUM_CLASSES = 10`, `NULL_CLASS = 10`).
2. **Noise Schedule & `q_sample`** ($T = 200$).
3. **`ConditionalTinyUNet(base_ch=64, time_dim=64, num_classes=10)`**: δέχεται `(x, t, y)`.
4. **Εκπαίδευση**: `15` epochs με `AdamW(lr=2e-4)` και `15%` label dropout.
5. **Διαδραστικό `sample_by_class()`**: εκτελεί CFG με `guidance_scale=3.0` και παράγει `8` εικόνες (`2 × 4` πλέγμα) για κάθε prompt.

## Κύριες Υπερπαράμετροι

| Παράμετρος | Τιμή | Σημασία |
|---|---|---|
| `T` | `200` | Βήματα διάχυσης |
| `base_ch` / `time_dim` | `64` / `64` | Διαστάσεις `ConditionalTinyUNet` |
| `label dropout` | `0.15` | Πιθανότητα αντικατάστασης με `NULL_CLASS` |
| `guidance_scale` | `3.0` | Ισχύς Classifier-Free Guidance |
| `epochs` / `lr` | `15` / `2e-4` | `AdamW` |

## Τι Παράγει

- **Κονσόλα**: πρόοδος MSE loss ανά epoch, κατάλογος διαθέσιμων επιλογών (`0–9` & ονόματα κλάσεων).
- **Διαδραστικό Γράφημα**: για κάθε prompt (`sneakers`, `bag`, `coat` κ.λπ.), πλέγμα `2 × 4` νέων εικόνων της ζητούμενης κατηγορίας. Πληκτρολόγησε `exit` (ή `quit` / `q`) για έξοδο.

## Εκτέλεση & Απαιτήσεις

```bash
pip install torch torchvision matplotlib
python 20_Conditional_DDPM_CFG.py
```

## Προτάσεις Πειραματισμού

- Δοκίμασε `guidance_scale=1.0` (χωρίς ενίσχυση), `3.0` και `7.0` για να δεις τη σχέση ποιότητας vs ποικιλίας.
- Αντικατάστησε τα `label_emb` με δύο κατηγορίες (π.χ. `0.5 * emb(sneaker) + 0.5 * emb(boot)`) για παραγωγή υβριδικών σχεδίων!

---

[← Προηγούμενο: 19. DDPM σε Fashion-MNIST](19_DDPM_FashionMNIST.md) · [Ευρετήριο (README.md)](README.md) · [Επόμενο: 21. SD-Turbo (Text-to-Image) →](21_Text_to_Image_SD_Turbo.md)
