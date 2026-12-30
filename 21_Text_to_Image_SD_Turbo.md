# 21. Δημιουργία Εικόνας από Κείμενο (SD-Turbo με diffusers)

| Πεδίο | Πληροφορία |
|---|---|
| **Ενότητα σημειώσεων** | `10.3` — Προεκπαιδευμένο Latent Diffusion (Text-to-Image) |
| **Αρχείο κώδικα** | [21_Text_to_Image_SD_Turbo.py](21_Text_to_Image_SD_Turbo.py) |
| **Μοντέλο** | `stabilityai/sd-turbo` (αυτόματη λήψη από Hugging Face) |
| **Hardware** | Ισχυρά συνιστάται GPU (`fp16` σε CUDA / `fp32` σε CPU) |
| **Βιβλιοθήκες** | `diffusers`, `transformers`, `accelerate`, `torch`, `matplotlib` |

---

## Στόχος

Χρήση ενός πραγματικού **Latent Diffusion Model (`SD-Turbo`)** μέσω της βιβλιοθήκης Hugging Face `diffusers`, ώστε:
1. Να δούμε τα **3 PyTorch υπο-δίκτυα** του pipeline (`CLIP Text Encoder`, `Latent U-Net`, `VAE`) και το μέγεθός τους σε εκατομμύρια παραμέτρους,
2. Να συγκρίνουμε παραγωγή `512 × 512` σε **1, 2 και 4 βήματα denoising**,
3. Να δημιουργούμε εικόνες διαδραστικά από δικά μας αγγλικά prompts.

## Θεωρία & Βασικές Έννοιες

- **Latent Diffusion**: αντί το U-Net να τρέχει απευθείας στα pixels (`512×512×3`), τρέχει στον συμπιεσμένο χώρο του **VAE** (`64×64×4`), με πολύ μικρότερο υπολογιστικό κόστος.
- **Adversarial Diffusion Distillation (`SD-Turbo`)**: επιτρέπει παραγωγή υψηλής ποιότητας σε **1–4 βήματα** (αντί για 20–50).
- **Κρίσιμη ρύθμιση**: στο `SD-Turbo` το `guidance_scale` **πρέπει να είναι `0.0`**.

## Ροή Εκτέλεσης

1. **Επιλογή συσκευής & `dtype`**: `float16` (`variant="fp16"`) σε CUDA, `float32` σε CPU.
2. **Φόρτωση `AutoPipelineForText2Image.from_pretrained("stabilityai/sd-turbo")`** και εκτύπωση παραμέτρων των `text_encoder`, `unet`, `vae`.
3. **Σύγκριση βημάτων `[1, 2, 4]`**: ίδιο seed (`42`) και ίδιο prompt (`"a cute small robot painting a canvas in a sunlit studio, detailed digital art"`).
4. **Interactive Text-to-Image loop**: `num_inference_steps=4`, `guidance_scale=0.0` (`exit` για τερματισμό).

## Κύριες Ρυθμίσεις

| Παράμετρος | Τιμή | Σημασία |
|---|---|---|
| `model_id` | `"stabilityai/sd-turbo"` | Προεκπαιδευμένο μοντέλο Hugging Face |
| `steps_list` | `[1, 2, 4]` | Σύγκριση ταχύτητας & λεπτομέρειας |
| `guidance_scale` | `0.0` | Υποχρεωτικό για SD-Turbo |
| `seed` | `42` | `torch.Generator` για αναπαραγωγιμότητα |

## Τι Παράγει

- **Κονσόλα**: συσκευή/dtype και εκατομμύρια παραμέτρων για `CLIP Text Encoder`, `Latent U-Net`, `VAE`.
- **Γράφημα 1 (`1 × 3`)**: σύγκριση εικόνων `512 × 512` για `1`, `2` και `4` steps με χρόνο εκτέλεσης.
- **Διαδραστικό Γράφημα**: κάθε prompt που γράφεις παράγει εικόνα `512 × 512` με τον χρόνο δημιουργίας.

## Εκτέλεση & Απαιτήσεις

```bash
pip install diffusers transformers accelerate torch matplotlib
python 21_Text_to_Image_SD_Turbo.py
```

> **Σημείωση τοπικής συμβατότητας**: Στο αρχικό Colab notebook η πρώτη εντολή ήταν `!pip install -q diffusers transformers accelerate` (σύνταξη IPython/Colab που προκαλεί `SyntaxError` σε σκέτο Python). Στο [21_Text_to_Image_SD_Turbo.py](21_Text_to_Image_SD_Turbo.py) έχει μπει σε σχόλιο — εγκατέστησε τα πακέτα μία φορά με `pip install` πριν την εκτέλεση. Απαιτείται internet και χώρος δίσκου κατά την πρώτη λήψη του `stabilityai/sd-turbo`.

## Προτάσεις Πειραματισμού

- Δοκίμασε σταθερό seed με μικρές αλλαγές στο prompt (π.χ. στυλ φωτισμού ή υλικού).
- Παρατήρησε τη διαφορά χρόνου και ευκρίνειας ανάμεσα σε `1 step` και `4 steps`.

---

[← Προηγούμενο: 20. Conditional DDPM (CFG)](20_Conditional_DDPM_CFG.md) · [Ευρετήριο (README.md)](README.md) · [Επόμενο: 22. Inpainting με RePaint →](22_Diffusion_Inpainting_RePaint.md)
