# 25. Παραγωγή 3D Μοντέλων (Mini-PointCloud-Diffusion)

| Πεδίο | Πληροφορία |
|---|---|
| **Ενότητα σημειώσεων** | `10.7` — Conditional 3D Point-Cloud Generation & Morphing |
| **Αρχείο κώδικα** | [25_Mini_PointCloud_Diffusion_3D.py](25_Mini_PointCloud_Diffusion_3D.py) |
| **Dataset** | `1.200` συνθετικά 3D Point Clouds (`4` σχήματα × `300`, `256` σημεία `xyz`) |
| **Hardware** | GPU (`80` epochs) ή CPU (`45` epochs — γρήγορη εκτέλεση!) |
| **Βιβλιοθήκες** | `numpy`, `torch`, `matplotlib` |

---

## Στόχος

Εκπαίδευση ενός **Conditional 3D Point-Cloud Diffusion** μοντέλου που «σμιλεύει» τυχαία 3D νέφη σημείων σε 4 κατηγορίες (**Sphere / Σφαίρα**, **Torus / Ντόνατ**, **Cube / Κύβος**, **Cone / Κώνος**) — και επιτρέπει **διαδραστική μίξη (morphing) σχημάτων** (π.χ. `sphere+cube` ή `torus+cone`).

## Θεωρία & Βασικές Έννοιες

- **Ανεξαρτησία από το πλήθος σημείων (Permutation Equivariance)**: επειδή το `PointBlock` επεξεργάζεται κάθε σημείο ανεξάρτητα, το μοντέλο εκπαιδεύεται με **256 σημεία**, αλλά κατά την παραγωγή μπορεί να δημιουργήσει **600 ή 800 σημεία**!
- **FiLM Conditioning (`scale` & `shift`)**: σε κάθε `PointBlock`, το `cond = time_emb(t) + shape_vec` ρυθμίζει δυναμικά τις ενεργοποιήσεις: `h + silu(fc(h) * (1 + scale) + shift)`.
- **Shape Morphing**: ο μέσος όρος των `shape_emb` δύο σχημάτων παράγει ενδιάμεσα υβριδικά 3D σχήματα.

## Αρχιτεκτονική `MiniPointCloudDiffusion`

- `time_emb` (`SinusoidalPosEmb(64)` + `Linear` + `SiLU`) + `shape_emb = Embedding(4, 64)`.
- `in_proj: Linear(3, 128)` → `3 × PointBlock(128, 64)` → `out_proj: Linear(128, 3)`.

## Κύριες Υπερπαράμετροι

| Παράμετρος | Τιμή | Σημασία |
|---|---|---|
| `N_TRAIN_POINTS` | `256` | Σημεία ανά νέφος στην εκπαίδευση |
| `N_PER_CLASS` | `300` | Σύνολο `1.200` 3D μοντέλα |
| `T` / `betas` | `150` / `linspace(1e-4, 0.08, 150)` | 3D noise schedule |
| `epochs` | `80` (GPU) / `45` (CPU) | `AdamW(lr=1e-3)`, `batch_size=32` |
| `n_points` (generation) | `600` (demos) / `800` (interactive) | Πυκνότερη παραγωγή |

## Τι Παράγει

- **Κονσόλα**: πρόοδος MSE Loss ανά 15 epochs & οδηγίες για το διαδραστικό prompt.
- **Γράφημα 1 (`1 × 5`, 3D)**: πώς «σμιλεύεται» ένα **3D Ντόνατ (Torus)** από `t=149 → 0` (600 σημεία).
- **Γράφημα 2 (`1 × 4`, 3D)**: και τα 4 νέα 3D σχήματα δίπλα-δίπλα (χρωματισμός κατά άξονα `z`).
- **Διαδραστικός 3D Generator**: δέχεται αγγλικές ή ελληνικές λέξεις (`sphere`/`σφαιρα`, `torus`/`donut`/`ντονατ`, `cube`/`κυβος`, `cone`/`κωνος`) και συνδυασμούς με `+` (π.χ. `sphere+cube`, `exit` για έξοδο).

## Εκτέλεση & Απαιτήσεις

```bash
pip install numpy torch matplotlib
python 25_Mini_PointCloud_Diffusion_3D.py
```

## Προτάσεις Πειραματισμού

- Δοκίμασε τριπλό συνδυασμό όπως `sphere+torus+cone` ή παραγωγή με `n_points=2000`.
- Πρόσθεσε ένα 5ο σχήμα (π.χ. **κύλινδρο** ή **πυραμίδα**).

---

[← Προηγούμενο: 24. Diffusion Policy (Ρομποτική)](24_Diffusion_Policy_Robotics.md) · [Ευρετήριο (README.md)](README.md) · [Επόμενο: 26. Diffusion Live Sculpting →](26_Diffusion_Live_Sculpting.md)
