# Predicting Global Layers Needed and Ranking Setups in Hybrid Attention Without Training Candidate Models

Code for the CIS 6200 (Emerging Theory of LLMs, UPenn, Fall 2026) final project by Ruizhe Dai.

## How to run

All experiments were run in Google Colab (A100 / L4 GPUs) with PyTorch. The notebooks are kept exactly as they were run, with their outputs, so every number in the report can be read directly from the saved outputs without re-running anything.

- `notebooks/cis6200_exp_CDE.ipynb` holds the shared code: data generation (k-hop), the model (pre-LN Transformer, width 128, 4 heads, RoPE, MLP 512, local and global layers), training, the framework's prediction function and the search for the fewest global layers. Every other notebook first loads this notebook's code from Google Drive, so keep all notebooks in the same Drive folder (e.g. `MyDrive/Colab Notebooks`).
- Results are cached as CSV files in an output folder on Drive (`MyDrive/cis6200_pilot` by default); a notebook skips runs that are already in its CSV. Those CSVs are in `results/`. Large per-position files are gzipped (`*.csv.gz`); run `gunzip` on them before running the notebooks, which expect the original `.csv` names.
- Notebooks can be opened in any order to read their saved outputs; all results are in these outputs and `results/`. To re-run a notebook, copy `results/` into `MyDrive/cis6200_pilot` first; otherwise the notebook does not find the recorded runs and trains every model again from scratch. Saved models (`.pt`) are not included because the files are too large for GitHub, so the analysis cells that read a model's internals (probes, attention, ablation) retrain the models they use.

## Where each result in the report comes from

Cell numbers count from 0 in the saved notebooks.

| Report item | Notebook | Cells |
|---|---|---|
| Placement (local first, interleaved, global first; Appendix figure) | `cis6200_exp_CDE` cell 19 and `results_v5.csv` (local first, interleaved); `cis6200_placement_bottom` cells 9, 12 (global first); `figures/fig_placement.py` | — |
| Local layers trained alone (e.g. 8L W8 reaches 12 hops) | `cis6200_local_capacity`; re-run in `cis6200_local_used` cell 12 | — |
| Unseen-setup grid, seed 0 (k-hop) | `cis6200_rules_together` | — |
| Unseen-setup grid, seeds 1–2 (k-hop and VT); Table 1 (exact 64% / 42% vs. 39% / 36%, avg. error) | `cis6200_grid_seeds` | 10–20, 44 |
| Prediction error distribution (Appendix) | `cis6200_grid_seeds` | 29, 37; `figures/fig_pred_dist.py` |
| Training fix attempts (hop supervision, pre-training local layers, learning rate) | `cis6200_grid_seeds` | 21–25 |
| Per-layer probes, 8L W8 (Figure 6, "requiring more") | `cis6200_why_gap_heldout` (probes); `cis6200_grid_seeds` cell 31; `figures/fig_rphase.py` | — |
| Probes on 5 more k-hop setups; VT probes | `cis6200_followups` | 8–13 |
| Global layers beyond doubling: head ablation and attention heatmap (4-global-layer model) | `cis6200_followups` | 4–7, 20 |
| Ranking under a fixed budget, k-hop (same FLOPs, same depth) | `cis6200_iso_compute_v2` | 16–18 |
| Ranking under a fixed budget, VT | `cis6200_iso_compute_v2` | 33–36 |
| Figure 1 (budget figure) | `figures/fig_budget.py` (reads `results/iso_compute_v3.csv`, `results/iso_vt_K24_result.csv`) | — |
| VT pick across 3 seeds; long-hop test for the untrainable VT pick | `cis6200_followups` | 14–17 |
| Hop length distributions | `figures/fig_hop_lengths.py` (same generators as the notebooks) | — |

`notebooks/extra/` holds exploratory notebooks that are not used in the report.

## Figure scripts

| Report figure | Script | Input |
|---|---|---|
| Figure 1: hops reached under a fixed budget | `figures/fig_budget.py` | `results/iso_compute_v3.csv`, `results/iso_vt_K24_result.csv` |
| Figure 2: attention heatmap of the 4-global-layer model | made inside `notebooks/cis6200_followups.ipynb`, cell 20 | the saved 4-global-layer model |
| Figure 3: global layers needed under three placements | `figures/fig_placement.py` | `expE_placement_all.csv` |
| Figure 4: prediction error distribution | `figures/fig_pred_dist.py` | `result1_pred_vs_meas.csv` |
| Figure 5: hop length distributions | `figures/fig_hop_lengths.py` | none (regenerates the data, no GPU) |
| Figure 6: hops known after each local layer | `figures/fig_rphase.py` | numbers copied from `cis6200_grid_seeds` cell 31 |
Scripts that read CSVs look for them in Google Drive or the working folder.

## Running the code on your device
In case you want to run code on your device, please follow this instruction:
```bash
git clone https://github.com/JasonDai1219/CIS_6200_Project.git
cd CIS_6200_Project
pip install -r requirements.txt
python tests/test_framework.py
python scripts/predict.py --k 24 --delta 4 --W 8 --L 8
python scripts/predict.py --grid
python scripts/budget.py --task khop --budget flops
python scripts/train_one.py --task khop --K 24 --delta 4 --L 8 --W 8 --g 2
python scripts/find_g.py --task khop --K 24 --delta 4 --L 8 --W 8
python scripts/heldout.py --task khop --seeds 0 1 2
python scripts/heldout.py --task vt --seeds 0 1 2
python scripts/budget.py --task khop --budget flops --train
python scripts/budget.py --task vt --budget depth --train
```

## Requirements

Python 3.10+, `torch`, `numpy`, `pandas`, `matplotlib` (see `requirements.txt`). The notebooks expect Google Colab and Google Drive.
