# -*- coding: utf-8 -*-
"""
01. Lists vs NumPy vs PyTorch Tensors
Ενότητα σημειώσεων: 0

Σύγκριση ταχύτητας πολλαπλασιασμού πινάκων N×N σε Python Lists, NumPy, PyTorch CPU & GPU.
Πηγή: [] Deep Learning.ipynb ([]_deep_learning.py)
"""

# ==============================================================================
# 1. Εισαγωγή βιβλιοθηκών & έλεγχος hardware (CPU / T4 GPU)
# ==============================================================================

import time
import random
import numpy as np
import torch
import matplotlib.pyplot as plt

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("PyTorch version:", torch.__version__)
print("Active device:", device)
if device.type == "cuda":
    print("GPU:", torch.cuda.get_device_name(0))

# ==============================================================================
# 2. Συναρτήσεις πολλαπλασιασμού (Lists vs NumPy vs Tensors)
# Για την GPU χρησιμοποιούμε `torch.cuda.synchronize()` ώστε να μετράμε τον πραγματικό
# χρόνο ολοκλήρωσης και όχι μόνο τον χρόνο αποστολής της εντολής.
# ==============================================================================
def matmul_lists(A, B):
    N = len(A)
    C = [[0.0] * N for _ in range(N)]
    for i in range(N):
        for k in range(N):
            a_ik = A[i][k]
            for j in range(N):
                C[i][j] += a_ik * B[k][j]
    return C

def benchmark_small(N=200):
    print(f"--- Σύγκριση για N = {N}x{N} ---")

    # 1. Python Lists
    A_list = [[random.random() for _ in range(N)] for _ in range(N)]
    B_list = [[random.random() for _ in range(N)] for _ in range(N)]
    t0 = time.perf_counter()
    _ = matmul_lists(A_list, B_list)
    t_list = time.perf_counter() - t0

    # 2. NumPy (CPU)
    A_np = np.array(A_list, dtype=np.float32)
    B_np = np.array(B_list, dtype=np.float32)
    t0 = time.perf_counter()
    _ = A_np @ B_np
    t_np = time.perf_counter() - t0

    # 3. PyTorch Tensor (CPU)
    A_cpu = torch.tensor(A_np, device="cpu")
    B_cpu = torch.tensor(B_np, device="cpu")
    t0 = time.perf_counter()
    _ = A_cpu @ B_cpu
    t_torch_cpu = time.perf_counter() - t0

    results = {
        "Python Lists": t_list,
        "NumPy (CPU)": t_np,
        "PyTorch (CPU)": t_torch_cpu,
    }

    # 4. PyTorch Tensor (GPU, αν υπάρχει)
    if torch.cuda.is_available():
        A_gpu = A_cpu.to("cuda")
        B_gpu = B_cpu.to("cuda")
        # Warm-up (για να φορτωθούν οι CUDA kernels)
        _ = A_gpu @ B_gpu
        torch.cuda.synchronize()

        t0 = time.perf_counter()
        _ = A_gpu @ B_gpu
        torch.cuda.synchronize()
        results["PyTorch (GPU)"] = time.perf_counter() - t0

    for name, sec in results.items():
        print(f"{name:15s}: {sec*1000:8.3f} ms")
    return results

# ==============================================================================
# 3. Εκτέλεση & οπτικοποίηση (μικρό N — περιλαμβάνει Python Lists)
# ==============================================================================
N_small = 250  # Μην το βάλεις πολύ μεγάλο γιατί οι λίστες θα αργήσουν πολύ
res_small = benchmark_small(N=N_small)

names = list(res_small.keys())
times_ms = [v * 1000 for v in res_small.values()]

plt.figure(figsize=(7, 4))
plt.bar(names, times_ms, color=["#d9534f", "#5bc0de", "#0275d8", "#5cb85c"][:len(names)])
plt.yscale("log")  # Λογαριθμική κλίμακα γιατί η διαφορά είναι τεράστια
plt.ylabel("Χρόνος (ms) - log scale")
plt.title(f"Πολλαπλασιασμός πινάκων {N_small}x{N_small}")
plt.grid(axis="y", alpha=0.3)
plt.show()

# ==============================================================================
# 4. Μεγάλο N: NumPy vs PyTorch CPU vs T4 GPU
# Εδώ παραλείπουμε τις Python lists. Σε μεγάλα $N$ φαίνεται το πραγματικό πλεονέκτημα της GPU.
# ==============================================================================
def benchmark_large(N=2000, repeats=3):
    print(f"--- Σύγκριση για N = {N}x{N} (μέσος όρος {repeats} εκτελέσεων) ---")
    A_np = np.random.rand(N, N).astype(np.float32)
    B_np = np.random.rand(N, N).astype(np.float32)

    # NumPy
    times = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        _ = A_np @ B_np
        times.append(time.perf_counter() - t0)
    t_np = np.mean(times)

    # PyTorch CPU
    A_cpu = torch.from_numpy(A_np)
    B_cpu = torch.from_numpy(B_np)
    times = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        _ = A_cpu @ B_cpu
        times.append(time.perf_counter() - t0)
    t_cpu = np.mean(times)

    print(f"NumPy (CPU)    : {t_np*1000:8.2f} ms")
    print(f"PyTorch (CPU)  : {t_cpu*1000:8.2f} ms")

    if torch.cuda.is_available():
        A_gpu = A_cpu.to("cuda")
        B_gpu = B_cpu.to("cuda")
        _ = A_gpu @ B_gpu
        torch.cuda.synchronize()

        times = []
        for _ in range(repeats):
            t0 = time.perf_counter()
            _ = A_gpu @ B_gpu
            torch.cuda.synchronize()
            times.append(time.perf_counter() - t0)
        t_gpu = np.mean(times)
        print(f"PyTorch (GPU)  : {t_gpu*1000:8.2f} ms  (speedup vs NumPy: {t_np/t_gpu:.1f}x)")

benchmark_large(N=2000)
