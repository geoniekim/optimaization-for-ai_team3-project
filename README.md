# Developing a Faster-Converging LP Algorithm via Deep Unrolling



Optimization for AI final project · Team 03
20265025 김건


---

## 1. Motivation

This project builds on the paper we reviewed, *"PDHG-Unrolled Learning-to-Optimize Method for Large-Scale Linear Programming"*.

- **What the paper does:** it unrolls PDHG (primal-dual hybrid gradient) into **PDHG-Net**. The network produces a starting point, and **PDLP** runs from it to the final solution.
- **What the paper reports:** this converges faster than running PDLP alone.

Our question was:

> Can a well-designed unrolled model do more than *assist* PDLP? Can the **model alone get close to the optimum and remove most of the PDLP/PDHG iterations**?

To answer this, we designed **DU-PDHG-Net**. It unrolls the **PDLP-style update**, which has proven convergence stability, instead of plain PDHG.

## 2. Proposed Method

Overall pipeline:

```
LP data (c, A, b, l, u)
   └─ Scaling (Ruiz + ℓ2, normalized so that ‖G‖ ≤ 1)
        └─ DU-PDHG-Net (4 stages × 8 layers = 32 layers) → (x, y)
             └─ Pick the start with the smallest KKT error among 3 candidates
                  ① network (x, y)   ② network x, y = 0   ③ x = 0 (projected onto bounds), y = 0
                  └─ Restarted GPU PDHG until relative KKT ≤ tol
                       (falls back to PDLP if PDHG stalls)
```

**Why these candidates:**
- **Candidate ③** is the same start that untrained GPU-PDHG uses. Even when the network output is poor, the chosen start is therefore never worse than GPU-PDHG's start in terms of KKT error.
- **Candidate ②** covers problems where y = 0 is dual optimal. One example is PageRank, where c = 0.

### DU-PDHG-Net layer

Each layer updates two streams together.

**Latent step**
- Updates a latent vector z in the PDHG-Net style.
- Adds residual feedback (F_x, F_y) and LayerNorm.

**Explicit step**
- Updates the actual primal/dual variables (x, y) with an exact PDHG/PDLP step.
- Adds latent corrections β·tanh(P_x z) and γ·tanh(P_y z).
- Step sizes: τ_k = ρ_k/ω_k and σ_k = ρ_k·ω_k, where ρ_k = 0.99·sigmoid(a_k) and ω_k = ω₀·exp(b_k).
- After scaling, ‖G‖ ≤ 1, so τσ‖G‖² < 1. **The PDHG convergence condition therefore always holds, including during training.**
- With β = γ = 0 and θ = 1, the layer is exactly a standard PDHG/PDLP update.

### Stacking and training

- **4 stages × 8 layers.**
  - The 8 layers in a stage share the latent parameters (U, V, W, F, P, LayerNorm, …).
  - Per-layer scalars (a_k, b_k, θ_k, β_k, γ_k, …) are separate for each of the 32 layers.
- **Stage output:** a learned softmax-weighted average of the stage's 8 iterates.
- **Deep supervision:** the loss of stage s is weighted by s/10.
- **Three-phase training:** AdamW (weight decay 1e-4), gradient clipping 1.0.

  | Phase | Epochs | lr | Depth | Loss |
  |---|---|---|---|---|
  | A | 30 | 1e-4 | 1 stage | supervised |
  | B | 40 | 5e-5 | random 2–4 stages | supervised + 0.1·KKT |
  | C | 30 | 2e-5 | 4 stages | α·supervised + KKT (α: 1 → 0.1) |

## 3. Experimental Setup

| Problem | Size | Data (train / val / test) | Target tol |
|---|---|---|---|
| PageRank LP (BA graph, α = 0.85) | n = 10³, 10⁴, 10⁵ | 90 / 10 / 10 | 10⁻⁸ |
| IP (Balanced Item Placement), IP-S | 31,350 variables, 15,525 constraints | 45 / 5 / 10 | 10⁻⁴ |
| WA (Workload Apportionment), WA-S | 80,800 variables, 98,830 constraints | 45 / 5 / 10 | 10⁻⁴ |

**Labels**
- PageRank: computed by an iterative method.
- IP and WA: solved with OR-Tools PDLP to relative KKT 10⁻⁶ and 10⁻⁵ respectively.

**Baseline PDHG-Net:** the paper's architecture (4 layers, width 64), trained with Adam (lr 1e-4).

**Timing:** averaged over 10 test instances. Each measurement includes:
- the CPU→GPU transfer,
- inference,
- candidate selection,
- solver iterations,
- mapping back to the original coordinates and copying the result to the CPU.

**Hardware and software**
- RTX 4080 SUPER 16 GB, Ryzen 9 7950X3D, 32 GB RAM, Windows 11.
- Python 3.10, PyTorch 2.7.1 (CUDA 12.6), OR-Tools 9.14.

The full formulation of each problem and how its data are generated are in the *experimental setup* section of the report.

## 4. Results

### 4.1 Reproducing the paper (PDHG-Net + PDLP vs. PDLP)

Before the main experiments, we checked that our PDHG-Net implementation reproduces the paper's results.

| Task | PDLP time | PDHG-Net+PDLP time | Iteration reduction (ours) | Iteration reduction (paper, Table 2) |
|---|---|---|---|---|
| IP-S | 2.29 s | 2.50 s | **17.5 %** (403 → 333) | 19.6 % |
| WA-S | 36.0 s | 29.6 s | **19.7 %** (9,920 → 7,962) | 16.9 % |

- **Iterations:** the reductions are close to the paper's on both tasks.
- **Time on IP-S:** the gap is likely because we used a different PDLP implementation from the paper.

![KKT convergence and improvement](results/paper%20Implementation%20Verification%20experiments/pdhg-net%20IP%20WA%20KKT%20error%20convergence.png)
![solving time improvement](results/paper%20Implementation%20Verification%20experiments/solving%20time%20improvement.png)

### 4.2 Time to tolerance for six methods

| | CPU | GPU |
|---|---|---|
| Baseline solver | PDLP | GPU-PDHG |
| Paper's method | PDHG-Net + PDLP | PDHG-Net + GPU-PDHG |
| Proposed method | DU-PDHG-Net + PDLP | **DU-PDHG-Net** |

![algorithm comparison](results/project%20experiments/algorithm%20comprasion.png)

- **GPU:** DU-PDHG-Net is on par with the other GPU methods on most problems. **On IP-S it converges about 3× faster than GPU-PDHG.**
- **CPU:** the 32 unrolled layers cost a lot of computation, so DU-PDHG-Net + PDLP is slower than the existing methods.
- **PageRank n = 10³:** the problem is too small to benefit from GPU parallelism, so the CPU methods are faster.

### 4.3 Effect of DU-PDHG-Net on its own

![effect of DU-PDHG-Net](results/project%20experiments/effect%20of%20du-pdhg-net.png)

- **IP-S:** no extra PDHG iterations were needed. **The DU-PDHG-Net output alone already meets the tolerance.**
- **Other problems:** DU-PDHG-Net barely reduces the remaining solver iterations compared with GPU-PDHG.

### 4.4 Training curves

| PDHG-Net (IP-S / WA-S) | DU-PDHG-Net (IP-S / WA-S) |
|---|---|
| ![](results/paper%20Implementation%20Verification%20experiments/pdhg-net%20training%20IP-s.png) | ![](results/project%20experiments/du-pdhg-net%20training%20IP-s.png) |
| ![](results/paper%20Implementation%20Verification%20experiments/pdhg-net%20training%20WA-s.png) | ![](results/project%20experiments/du-pdhg-net%20training%20WA-s.png) |

The DU-PDHG-Net training curves for PageRank are in `results/project experiments/du-pdhg-net training pagerank n*.png`.

## 5. Limitations and Conclusion

**Limitations**
- **Clear gain on IP-S only.** On the other problems, DU-PDHG-Net did not clearly beat the paper's method. Possible causes are the model design or insufficient tuning.
- **Slower on CPU.**
  - The per-layer computation makes CPU runs slower than the existing methods.
  - Simply removing layers also hurt IP-S.
  - Layer count needs to be tuned together with the other hyperparameters.

**Conclusion:** on GPU, and on problems such as IP-S, a deep-unrolled model alone can reach the optimal solution.

## 6. Repository Structure

```
.
├── 딥 언롤링으로 더 수렴 빠른 LP 알고리즘 개발하기.docx   # final report (Korean)
├── requirements.txt
├── models/
│   ├── pdhg_net.py        # PDHG-Net from the paper (general LP)
│   └── du_pdhg_net.py     # proposed DU-PDHG-Net
├── experiments/
│   ├── PDHGNet_IP_WA_PDLP_(paper Implementation Verification experiments).ipynb
│   │       # IP/WA data generation → PDHG-Net training → benchmark vs. PDLP (paper Table 2)
│   ├── DU_PDHGNet_PageRank_IP_WA_(project experiments).ipynb
│   │       # DU-PDHG-Net 3-phase training → time-to-tol comparison of 6 methods
│   ├── pdhg_iplb_paper_S/          # IP/WA run outputs (config, labels, models, results, figures)
│   └── pdhg_pagerank_paper_fixed/  # PageRank run outputs (config, labels, models, results, figures)
└── results/
    ├── paper Implementation Verification experiments/   # figures: paper reproduction
    └── project experiments/                             # figures: project experiments
```

## 7. How to Run

```bash
# 1) Install the CUDA build of PyTorch that matches your driver
pip install torch --index-url https://download.pytorch.org/whl/cu126
# 2) Install the remaining dependencies
pip install -r requirements.txt
# 3) Run the notebooks in experiments/, in this order:
#    (1) PDHGNet_IP_WA_PDLP_(paper Implementation Verification experiments).ipynb
#    (2) DU_PDHGNet_PageRank_IP_WA_(project experiments).ipynb
```

**Working directory**
- Both notebooks look for their run folders relative to the current working directory (`os.getcwd()`). Run them from inside `experiments/`.
- To run them from somewhere else, set `PDHG_RUN_PARENT` / `DU_RUN_PARENT`.

**Data used by the DU-PDHG-Net notebook**
- It reads the labels and PDHG-Net checkpoints in `pdhg_pagerank_paper_fixed/` and `pdhg_iplb_paper_S/` without modifying them.
- IP/WA LPs are regenerated from their saved seeds.
- The raw PageRank LP datasets (`../pdhg_pagerank_paper/datasets`) are **not included** in this repository.

**Versions:** keep `networkx==3.4.2` and `ortools==9.14.6206` pinned. The generated graphs and the PDLP API depend on these versions.

## References

- *PDHG-Unrolled Learning-to-Optimize Method for Large-Scale Linear Programming.* ICML 2024.
- Applegate et al., *Practical Large-Scale Linear Programming using Primal-Dual Hybrid Gradient (PDLP).* NeurIPS 2021.
