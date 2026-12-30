# Βαθιά Μάθηση (Deep Learning) — Οργανωμένη Συλλογή Κώδικα

Οργανωμένη συλλογή **26 αυτόνομων προγραμμάτων** Βαθιάς Μάθησης σε Python (NumPy & PyTorch), χωρισμένων σε ζευγάρια `XX_Ονομα.py` (κώδικας) και `XX_Ονομα.md` (αναλυτική επεξήγηση, θεωρία, αρχιτεκτονική, υπερπαράμετροι & οδηγίες εκτέλεσης).

Η διαδρομή ξεκινά από τη σύγκριση ταχύτητας **Python Lists vs NumPy vs PyTorch Tensors** και προχωρά σταδιακά σε **Perceptron**, **Neural Networks**, **MLP**, **CNN**, **RNN / LSTM / GRU**, **Autoencoders**, **GANs** (6 εφαρμογές), **Transformers (mini-GPT)** και **Diffusion Models** (8 παραλλαγές & εφαρμογές: εικόνες, CFG, SD-Turbo, Inpainting, 3D μόρια, Ρομποτική, 3D point clouds & live sculpting).

---

## Χάρτης Μάθησης

```mermaid
flowchart LR
    A["01: Lists vs NumPy vs PyTorch"] --> B["02–03: Perceptron & NN (XOR)"]
    B --> C["04: MLP (MNIST)"]
    C --> D["05: CNN (CIFAR-10)"]
    C --> E["06–08: RNN → LSTM → GRU"]
    C --> F["09: Denoising Autoencoder"]
    F --> G["10–16: GANs (DCGAN, SRGAN, Pix2Pix, GANomaly, CTGAN, VAE-GAN)"]
    E --> H["17: Transformers (mini-GPT)"]
    F --> I["18–26: Diffusion (DDPM, CFG, SD-Turbo, RePaint, EDM, Policy, 3D)"]
```

---

## Περιεχόμενα

| # | Ενότητα | Ετικέτα / Εκφώνηση | Κώδικας |
|---:|---|---|---|
| 01 | **0:** Lists vs NumPy vs PyTorch Tensors | [01_Lists_vs_NumPy_vs_PyTorch.md](01_Lists_vs_NumPy_vs_PyTorch.md) | [01_Lists_vs_NumPy_vs_PyTorch.py](01_Lists_vs_NumPy_vs_PyTorch.py) |
| 02 | **1:** Perceptron σε NumPy (Forward Pass & Backpropagation) | [02_Perceptron_NumPy.md](02_Perceptron_NumPy.md) | [02_Perceptron_NumPy.py](02_Perceptron_NumPy.py) |
| 03 | **2:** Neural Network — NN (XOR σε NumPy & PyTorch Autograd) | [03_Neural_Network_XOR.md](03_Neural_Network_XOR.md) | [03_Neural_Network_XOR.py](03_Neural_Network_XOR.py) |
| 04 | **3:** Multi-Layer Perceptron — MLP (PyTorch & MNIST) | [04_MLP_MNIST.md](04_MLP_MNIST.md) | [04_MLP_MNIST.py](04_MLP_MNIST.py) |
| 05 | **4:** Convolutional Neural Networks — CNN (PyTorch & CIFAR-10) | [05_CNN_CIFAR10.md](05_CNN_CIFAR10.md) | [05_CNN_CIFAR10.py](05_CNN_CIFAR10.py) |
| 06 | **5:** Recurrent Neural Networks — RNN (Πρόβλεψη Χρονοσειρών) | [06_RNN_Time_Series.md](06_RNN_Time_Series.md) | [06_RNN_Time_Series.py](06_RNN_Time_Series.py) |
| 07 | **6a:** Long Short-Term Memory — LSTM (Πρόβλεψη Χρονοσειρών) | [07_LSTM_Time_Series.md](07_LSTM_Time_Series.md) | [07_LSTM_Time_Series.py](07_LSTM_Time_Series.py) |
| 08 | **6b:** Gated Recurrent Unit — GRU (και σύγκριση με LSTM) | [08_GRU_vs_LSTM.md](08_GRU_vs_LSTM.md) | [08_GRU_vs_LSTM.py](08_GRU_vs_LSTM.py) |
| 09 | **7:** Autoencoders (Συμπίεση & Denoising στο MNIST) | [09_Denoising_Autoencoder_MNIST.md](09_Denoising_Autoencoder_MNIST.md) | [09_Denoising_Autoencoder_MNIST.py](09_Denoising_Autoencoder_MNIST.py) |
| 10 | **8:** Generative Adversarial Networks — GAN (DCGAN στο MNIST) | [10_DCGAN_MNIST.md](10_DCGAN_MNIST.md) | [10_DCGAN_MNIST.py](10_DCGAN_MNIST.py) |
| 11 | **8.1:** Αύξηση Ανάλυσης 4× σε Πραγματικό Χρόνο (Mini-SRGAN) | [11_Mini_SRGAN_Super_Resolution.md](11_Mini_SRGAN_Super_Resolution.md) | [11_Mini_SRGAN_Super_Resolution.py](11_Mini_SRGAN_Super_Resolution.py) |
| 12 | **8.2:** Μετατροπή Εικόνας σε Εικόνα (Mini-Pix2Pix — Σκίτσο → Πλήρης Εικόνα) | [12_Mini_Pix2Pix_Sketch_to_Image.md](12_Mini_Pix2Pix_Sketch_to_Image.md) | [12_Mini_Pix2Pix_Sketch_to_Image.py](12_Mini_Pix2Pix_Sketch_to_Image.py) |
| 13 | **8.3:** Ανίχνευση Ανωμαλιών με GAN (Mini-GANomaly) | [13_Mini_GANomaly_Anomaly_Detection.md](13_Mini_GANomaly_Anomaly_Detection.md) | [13_Mini_GANomaly_Anomaly_Detection.py](13_Mini_GANomaly_Anomaly_Detection.py) |
| 14 | **8.4:** Συνθετικά Δεδομένα Πινάκων (Mini-CTGAN — Tabular Data) | [14_Mini_CTGAN_Tabular_Data.md](14_Mini_CTGAN_Tabular_Data.md) | [14_Mini_CTGAN_Tabular_Data.py](14_Mini_CTGAN_Tabular_Data.py) |
| 15 | **8.5:** VAE Decoder με GAN Loss (Mini-VAE-GAN) | [15_Mini_VAE_GAN.md](15_Mini_VAE_GAN.md) | [15_Mini_VAE_GAN.py](15_Mini_VAE_GAN.py) |
| 16 | **8.6:** Δημιουργία Εικόνας από Θόρυβο (GAN Live Evolution) | [16_GAN_Live_Evolution.md](16_GAN_Live_Evolution.md) | [16_GAN_Live_Evolution.py](16_GAN_Live_Evolution.py) |
| 17 | **9:** Transformers (Self-Attention, Q/K/V & mini-GPT) | [17_Transformers_MiniGPT.md](17_Transformers_MiniGPT.md) | [17_Transformers_MiniGPT.py](17_Transformers_MiniGPT.py) |
| 18 | **10:** Diffusion Models (Απλό DDPM σε MNIST) | [18_DDPM_MNIST.md](18_DDPM_MNIST.md) | [18_DDPM_MNIST.py](18_DDPM_MNIST.py) |
| 19 | **10.1:** DDPM σε Fashion-MNIST (TinyUNet 64 ch) | [19_DDPM_FashionMNIST.md](19_DDPM_FashionMNIST.md) | [19_DDPM_FashionMNIST.py](19_DDPM_FashionMNIST.py) |
| 20 | **10.2:** Conditional DDPM με Classifier-Free Guidance (Fashion-MNIST) | [20_Conditional_DDPM_CFG.md](20_Conditional_DDPM_CFG.md) | [20_Conditional_DDPM_CFG.py](20_Conditional_DDPM_CFG.py) |
| 21 | **10.3:** Δημιουργία Εικόνας από Κείμενο (SD-Turbo με diffusers) | [21_Text_to_Image_SD_Turbo.md](21_Text_to_Image_SD_Turbo.md) | [21_Text_to_Image_SD_Turbo.py](21_Text_to_Image_SD_Turbo.py) |
| 22 | **10.4:** Επεξεργασία Εικόνων — Inpainting με Diffusion (RePaint) | [22_Diffusion_Inpainting_RePaint.md](22_Diffusion_Inpainting_RePaint.md) | [22_Diffusion_Inpainting_RePaint.py](22_Diffusion_Inpainting_RePaint.py) |
| 23 | **10.5:** Σχεδιασμός Μορίων σε 3D (Mini-EDM — Equivariant Diffusion) | [23_Mini_EDM_3D_Molecules.md](23_Mini_EDM_3D_Molecules.md) | [23_Mini_EDM_3D_Molecules.py](23_Mini_EDM_3D_Molecules.py) |
| 24 | **10.6:** Ρομποτική (Diffusion Policy — Αποφυγή Εμποδίου) | [24_Diffusion_Policy_Robotics.md](24_Diffusion_Policy_Robotics.md) | [24_Diffusion_Policy_Robotics.py](24_Diffusion_Policy_Robotics.py) |
| 25 | **10.7:** Παραγωγή 3D Μοντέλων (Mini-PointCloud-Diffusion) | [25_Mini_PointCloud_Diffusion_3D.md](25_Mini_PointCloud_Diffusion_3D.md) | [25_Mini_PointCloud_Diffusion_3D.py](25_Mini_PointCloud_Diffusion_3D.py) |
| 26 | **10.8:** Πώς το Μοντέλο Σμιλεύει τον Θόρυβο (Diffusion Live Sculpting) | [26_Diffusion_Live_Sculpting.md](26_Diffusion_Live_Sculpting.md) | [26_Diffusion_Live_Sculpting.py](26_Diffusion_Live_Sculpting.py) |

---

## Δομή Φακέλου

```text
Deep Learning/
├── .gitignore
├── README.md
├── requirements.txt
├── 01_Lists_vs_NumPy_vs_PyTorch.md
├── 01_Lists_vs_NumPy_vs_PyTorch.py
├── 02_Perceptron_NumPy.md
├── 02_Perceptron_NumPy.py
├── ...
├── 26_Diffusion_Live_Sculpting.md
└── 26_Diffusion_Live_Sculpting.py
```

> **Αντιστοίχιση με το αρχικό notebook**: Τα αριθμημένα προθέματα `01_`–`26_` ακολουθούν συνεχή αρίθμηση αρχείων για σωστή αλφαβητική ταξινόμηση στο GitHub/Explorer, ενώ η στήλη **Ενότητα** διατηρεί την αρχική αρίθμηση μαθημάτων (`0`–`10`, με υποενότητες `8.1–8.6` για τα GANs και `10.1–10.8` για τα Diffusion Models). Τα προγράμματα `19` και `20` δεν είχαν ξεχωριστή επικεφαλίδα markdown στο αρχικό αρχείο και διαχωρίστηκαν βάσει της αυτόνομης δομής τους.

---

## Εγκατάσταση & Εξαρτήσεις

### Εγκατάσταση όλων των εξαρτήσεων

```bash
pip install -r requirements.txt
```

### Βασικά πακέτα (καλύπτουν τα περισσότερα προγράμματα)

```bash
pip install numpy torch torchvision matplotlib
```

*(Για υποστήριξη NVIDIA CUDA, εγκατέστησε το PyTorch από τον επίσημο οδηγό του pytorch.org ανάλογα με την έκδοση CUDA του συστήματός σου.)*

### Επιπλέον πακέτα ανά πρόγραμμα

| Πακέτο | Απαιτείται από | Εντολή εγκατάστασης |
|---|---|---|
| `scikit-learn` | `13_Mini_GANomaly`, `14_Mini_CTGAN` | `pip install scikit-learn` |
| `pandas` | `14_Mini_CTGAN` | `pip install pandas` |
| `diffusers`, `transformers`, `accelerate` | `21_Text_to_Image_SD_Turbo` | `pip install diffusers transformers accelerate` |
| `ipython` *(προαιρετικό)* | `16_GAN_Live_Evolution`, `26_Diffusion_Live_Sculpting` | `pip install ipython` *(μόνο σε notebooks/Colab)* |

---

## Εκτέλεση & Χρήσιμες Σημειώσεις

### Παράδειγμα εκτέλεσης

```bash
python 01_Lists_vs_NumPy_vs_PyTorch.py
python 17_Transformers_MiniGPT.py
```

### Σημειώσεις για τοπική εκτέλεση (Windows / CPU / GPU)

- **Αυτόματη επιλογή GPU / CPU**: Όλα τα προγράμματα PyTorch ελέγχουν αυτόματα αν υπάρχει διαθέσιμη GPU (`torch.cuda.is_available()`) και, όπου απαιτείται (`11`, `12`, `13`, `15`, `16`, `22`, `25`, `26`), προσαρμόζουν αυτόματα το μέγεθος του dataset ή τα epochs σε CPU για γρηγορότερη εκτέλεση.
- **Προτεινόμενη GPU**: Τα προγράμματα `05`, `10`, `11`, `12`, `15`, `16`, `18`, `19`, `20`, `21`, `22`, `26` τρέχουν πολύ ταχύτερα σε GPU (π.χ. Colab T4 ή τοπική NVIDIA CUDA).
- **Windows & `num_workers` (`05_CNN_CIFAR10.py`)**: Το `DataLoader` χρησιμοποιεί `num_workers=2`. Σε Windows εκτός Colab/Jupyter, αν προκύψει σφάλμα multiprocessing, άλλαξέ το σε `num_workers=0`.
- **Μικρές προσαρμογές συμβατότητας Python**:
  - Στο `21_Text_to_Image_SD_Turbo.py`, η εντολή `!pip install -q diffusers transformers accelerate` του Colab έχει μπει σε σχόλιο ώστε το αρχείο να είναι έγκυρο script Python.
  - Στα `16_GAN_Live_Evolution.py` και `26_Diffusion_Live_Sculpting.py`, η εισαγωγή `from IPython.display import clear_output` έχει τυλιχθεί σε `try/except ImportError`, ώστε να λειτουργούν τόσο σε Colab/Jupyter (ζωντανή ανανέωση επί τόπου) όσο και σε απλό τερματικό χωρίς `IPython`.
- **Διαδραστικά προγράμματα (`20`, `21`, `25`)**: Ζητούν είσοδο από τον χρήστη (`input()`). Γράψε `exit` (ή `quit` / `q`) για τερματισμό.
- **Αυτόματη λήψη δεδομένων**: Τα datasets (`MNIST`, `Fashion-MNIST`, `CIFAR-10`) αποθηκεύονται αυτόματα στον φάκελο `./data/` (αγνοείται από το `.gitignore`). Το `21_Text_to_Image_SD_Turbo.py` κατεβάζει το προεκπαιδευμένο μοντέλο `stabilityai/sd-turbo` από το Hugging Face κατά την πρώτη εκτέλεση.

---
