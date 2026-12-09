# Generative Trajectory Forecasting and Relational Graph Reinforcement Learning for Scalable mmWave RIS Allocation

Official code repository for the **WONS 2027** paper:

> **Generative Trajectory Forecasting and Relational Graph Reinforcement Learning for Scalable mmWave RIS Allocation**  
> Martin Mark Zan, Markus Rupp, and Stefan Schwarz  
> Institute of Telecommunications, TU Wien, Vienna, Austria  
> **Preprint:** [arXiv:2612.10903](https://arxiv.org/abs/2612.10903)

---

## Overview

This codebase implements a proactive, scalable resource allocation framework for shared Reconfigurable Intelligent Surface (RIS) pools in mobile multi-cell 26 GHz mmWave networks:

- **Urban Vehicular Environment (`src/environment.py`):** $1024\,\text{m} \times 1024\,\text{m}$ Manhattan street grid ($64\,\text{m}$ street spacing, $\sim 1000$ moving vehicles at $10\text{–}15\,\text{m/s}$, $8$ base stations, $\sim 100$ shared RIS panels with $M_{\text{ris}} = 16\,384$ elements) with 3GPP TR 38.901 Urban Micro path loss and spatially correlated LOS/NLOS blockage and log-normal shadow fading maps. Allocations are held for $H = 10$ frames ($10\,\text{s}$) across $T_{\max} = 40$ frames.
- **Modular Trajectory Forecasters (`src/forecaster.py`):** Four forecasting modes sharing an identical graph interface:
  - `none` — myopic static baseline (no forecasting),
  - `cv` — kinematic constant-velocity extrapolation,
  - `rnn` — deterministic GRU sequence-to-sequence trajectory predictor,
  - `cvae` — probabilistic Conditional Variational Autoencoder ($M = 20$ trajectory samples providing both displacement forecasts and spatial uncertainty).
- **Relational GNN Policy & PPO (`src/models.py`, `scripts/train.py`):** A permutation-equivariant heterogeneous GNN (`WeightedEdgeConv` over 6 directed relations) scores all candidate RISs in a single forward pass, selects $K$ active panels via a Plackett-Luce distribution augmented with a diminishing-returns marginal-gain reach heuristic, associates RISs with base stations through a bilinear matching head, and trains across budgets $K \in [10, 100]$ with a budget-conditioned PPO critic.
- **Baselines (`src/baselines.py`):** No RIS (direct path only), Random Assignment, Iterative Greedy Optimization, and Idealistic Upper Bound.

---

## Repository Structure

```text
.
├── LICENSE
├── README.md
├── requirements.txt
├── scripts/
│   ├── config.yaml                # Simulation, channel, mobility, and training hyperparameters (Table I)
│   ├── train_forecaster.py        # Generate trajectory dataset & pre-train RNN / CVAE forecasters
│   ├── train.py                   # Train the relational GNN-PPO allocation policy
│   ├── test.py                    # Evaluate trained policy and baselines (single budget & budget sweep)
│   ├── plot_results.py            # Plot per-run evaluation metrics and budget sweep figures
│   ├── evaluate_maneuvers.py      # Compute maneuver-stratified trajectory error (Fig. 3 breakdown)
│   └── generate_paper_plots.py    # Reproduce paper figures (Figs. 1–3) from multi-seed run outputs
└── src/
    ├── __init__.py
    ├── baselines.py               # No RIS, Random, Iterative Greedy, and Idealistic baselines
    ├── environment.py             # Manhattan vehicular mobility, 3GPP UMi correlated channels & HeteroData graph
    ├── forecaster.py              # RNN and CVAE trajectory forecasters
    ├── metrics.py                 # Hard/smooth coverage, SNR, and Jain's fairness metrics
    ├── models.py                  # Heterogeneous R-GCN, Plackett-Luce actor, bilinear matching, PPO critic
    ├── utils.py                   # Spatially correlated Gaussian random field generator & utilities
    └── visualization.py           # Plotting utilities
```

---

## Installation

Python 3.10+ is recommended.

### GPU Setup (Tested Configuration — CUDA 12.8)

Create and activate a virtual environment, then install the tested package versions:

```bash
python -m venv .venv
# Linux / macOS:
source .venv/bin/activate
# Windows (PowerShell):
# .\.venv\Scripts\Activate.ps1

pip install -r requirements.txt
```

### CPU-Only or Other CUDA Versions

The codebase automatically falls back to CPU when CUDA is unavailable (note that full RL training is substantially slower on CPU, whereas inference and `quick_test` runs work comfortably on CPU). If you are running on CPU or a different CUDA version, install the matching PyTorch build from [pytorch.org](https://pytorch.org/get-started/locally/) first, and then install the remaining core dependencies:

```bash
pip install torch-geometric numpy scipy matplotlib PyYAML tensorboard tqdm networkx
```

---

## Reproducing the Experiments

All default hyperparameters matching Table I of the paper are defined in `scripts/config.yaml`. Run commands as Python modules from the repository root.

> **Quick smoke test:** Set `quick_test: True` in `scripts/config.yaml` to run a fast minimal pipeline (a few episodes and epochs) to verify your environment before launching full training.

### 1. Pre-train Trajectory Forecasters (`rnn` and `cvae`)

Generates the Manhattan mobility trajectory dataset under `forecaster/` and trains the supervised forecasters (`none` and `cv` require no pre-training):

```bash
python -m scripts.train_forecaster --forecast_mode rnn
python -m scripts.train_forecaster --forecast_mode cvae
```

Trained weights are saved to `forecaster/rnn.pth` and `forecaster/cvae.pth`.

### 2. Train the GNN-PPO Allocation Policies

Train each forecasting mode (`none`, `cv`, `rnn`, `cvae`) — in the paper, each mode is trained across three independent seeds (`v1`, `v2`, `v3`):

```bash
python -m scripts.train --forecast_mode none --exp_name none_v1
python -m scripts.train --forecast_mode cv   --exp_name cv_v1
python -m scripts.train --forecast_mode rnn  --exp_name rnn_v1
python -m scripts.train --forecast_mode cvae --exp_name cvae_v1
```

Checkpoints (`best_model.pth`) and TensorBoard / diagnostic logs are written to `runs/<exp_name>/`.

### 3. Evaluate Policies & Budget Sweep ($K \in \{10, 20, \dots, 100\}$)

Evaluates the trained GNN policy alongside all four baselines (`No RIS`, `Random`, `Iterative Greedy`, `Idealistic Upper Bound`) on unseen test realizations:

```bash
python -m scripts.test --forecast_mode rnn --exp_name rnn_v1
```

Results are saved to `runs/<exp_name>/eval_results.json` and `runs/<exp_name>/max_active_ris_comparison.json`.

### 4. Generate Plots & Maneuver Breakdown

- **Per-run plots:**
  ```bash
  python -m scripts.plot_results --exp_name rnn_v1
  ```
- **Maneuver-stratified trajectory error (Straight, 90° Turn, U-Turn, Full Fleet Average):**
  ```bash
  python -m scripts.evaluate_maneuvers
  ```
- **Paper figures (Figs. 1–3)** once `{none,cv,rnn,cvae}_v{1,2,3}` evaluations are available in `runs/`:
  ```bash
  python -m scripts.generate_paper_plots --runs_dir runs --out_dir paper_plots
  ```

---

## Citation

If you find this code useful in your research, please cite our paper:

```bibtex
@inproceedings{zan2027generative,
  author    = {Zan, Martin Mark and Rupp, Markus and Schwarz, Stefan},
  title     = {Generative Trajectory Forecasting and Relational Graph Reinforcement Learning for Scalable {mmWave} {RIS} Allocation},
  booktitle = {Proc. Wireless On-demand Network Systems and Services Conference (WONS)},
  year      = {2027},
  note      = {arXiv:2612.10903},
  url       = {https://arxiv.org/abs/2612.10903}
}
```

---

## Funding Acknowledgment

This research was funded in whole or in part by the Austrian Science Fund (FWF) [10.55776/PAT4490824](https://doi.org/10.55776/PAT4490824) ([https://rl-core.project.tuwien.ac.at/](https://rl-core.project.tuwien.ac.at/)).

## License

This project is released under the [MIT License](LICENSE).
