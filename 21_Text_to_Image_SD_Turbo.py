# -*- coding: utf-8 -*-
"""
21. Δημιουργία Εικόνας από Κείμενο (SD-Turbo με diffusers)
Ενότητα σημειώσεων: 10.3

Text-to-Image με το προεκπαιδευμένο stabilityai/sd-turbo (Latent Diffusion), σύγκριση 1/2/4 βημάτων και διαδραστικό prompt.
Πηγή: [] Deep Learning.ipynb ([]_deep_learning.py)
"""

# ==============================================================================
# 1. Εγκατάσταση βιβλιοθηκών στο Colab
# ==============================================================================
# Στο Google Colab / Jupyter τρέξε:
#   !pip install -q diffusers transformers accelerate
# Σε τοπικό τερματικό τρέξε:
#   pip install diffusers transformers accelerate

import time
import torch
import matplotlib.pyplot as plt
from diffusers import AutoPipelineForText2Image

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
dtype = torch.float16 if device.type == "cuda" else torch.float32
print(f"Active device: {device} | dtype: {dtype}")


# ==============================================================================
# 2. Φόρτωση προεκπαιδευμένου Latent Diffusion Model (SD-Turbo)
# ==============================================================================
model_id = "stabilityai/sd-turbo"
kwargs = {"torch_dtype": dtype}
if device.type == "cuda":
    kwargs["variant"] = "fp16"

pipe = AutoPipelineForText2Image.from_pretrained(model_id, **kwargs)
pipe = pipe.to(device)

# Δες τα 3 βασικά PyTorch nn.Module υπο-δίκτυα που είδαμε στη θεωρία!
print("\n--- Τα 3 PyTorch μέρη μέσα στο Latent Diffusion pipeline ---")
for name, module in [("CLIP Text Encoder", pipe.text_encoder),
                     ("Latent U-Net",      pipe.unet),
                     ("VAE (Enc + Dec)",   pipe.vae)]:
    n_params = sum(p.numel() for p in module.parameters())
    print(f"  {name:20s} | {n_params / 1e6:6.1f}M παράμετροι")


# ==============================================================================
# 3. Σύγκριση 1, 2 και 4 βημάτων denoising για το ίδιο prompt & seed
# ==============================================================================
prompt = "a cute small robot painting a canvas in a sunlit studio, detailed digital art"
steps_list = [1, 2, 4]

fig, axes = plt.subplots(1, len(steps_list), figsize=(13, 4.5))
for ax, steps in zip(axes, steps_list):
    gen = torch.Generator(device=device).manual_seed(42)
    t0 = time.perf_counter()
    # Προσοχή: στο SD-Turbo το guidance_scale ΠΡΕΠΕΙ να είναι 0.0
    img = pipe(
        prompt=prompt,
        num_inference_steps=steps,
        guidance_scale=0.0,
        generator=gen
    ).images[0]
    elapsed = time.perf_counter() - t0

    ax.imshow(img)
    ax.set_title(f"{steps} step(s) | {elapsed:.2f} s", fontweight="bold")
    ax.axis("off")

plt.suptitle(f"SD-Turbo (512×512): «{prompt}»", fontsize=11)
plt.tight_layout()
plt.show()

# ==============================================================================
# 4. Interactive Text-to-Image με δικά σου prompts
# ==============================================================================
print("Γράψε ένα prompt στα αγγλικά (ή 'exit' για έξοδο).\n")

while True:
    user_prompt = input("Prompt: ").strip()
    if user_prompt.lower() in ("exit", "quit", "q"):
        print("Τέλος!")
        break
    if not user_prompt:
        continue

    t0 = time.perf_counter()
    img = pipe(
        prompt=user_prompt,
        num_inference_steps=4,   # 4 βήματα δίνουν την καλύτερη ποιότητα στο SD-Turbo
        guidance_scale=0.0
    ).images[0]
    elapsed = time.perf_counter() - t0

    plt.figure(figsize=(5.5, 5.5))
    plt.imshow(img)
    plt.title(f"{user_prompt}\n({elapsed:.2f} s σε {device})", fontsize=9)
    plt.axis("off")
    plt.tight_layout()
    plt.show()
