# Predicting Global Layers Needed and Ranking Setups in Hybrid Attention Before Training

Code for the CIS 6200 (Emerging Theory of LLMs, UPenn, Fall 2026) final project by Ruizhe Dai.

The project asks how many global (full-attention) layers a model that mixes local and global attention needs to solve a $k$-hop lookup, and whether this can be computed before training. The framework takes $k$, the average hop length $\Delta$, the window $W$ and the number of local layers $L$:

- $r = W / \Delta$
- local layers: $h_1 = 0$, $h_2 = 1$, then $h_{j+1} = 2h_j$ if $h_j \le r$, else $h_j + r$; $H = h_L$
- global layers (placed after the local layers): $g = \lceil \log_2(k / H) \rceil$, and $g = 0$ when $H \ge k$

Read the other way, a setup with $L$, $W$, $g$ is estimated to reach $H \cdot 2^g$ hops, which ranks setups under a fixed budget.

## How to run

All experiments were run in Google Colab (A100 / L4 GPUs) with PyTorch. The notebooks are kept exactly as they were run, with their outputs, so every number in the report can be read directly from the saved outputs without re-running anything.

- `notebooks/cis6200_exp_CDE.ipynb` holds the shared code: data generation (k-hop), the model (pre-LN Transformer, width 128, 4 heads, RoPE, MLP 512, local and global layers), training, the framework's prediction function and the search for the fewest global layers. Every other notebook first loads this notebook's code from Google Drive (cell "载入之前的代码"), so keep all notebooks in the same Drive folder (e.g. `MyDrive/Colab Notebooks`).
- Results are cached as CSV files in an output folder on Drive (`MyDrive/cis6200_pilot` by default); a notebook skips runs that are already in its CSV. A few of these CSVs are in `results/`.
- Comments and printed text inside the notebooks are in Chinese. Each notebook starts with a markdown cell describing what it tests and the criterion it uses, written before the experiment was run.

## Where each result in the report comes from

Cell numbers count from 0 in the saved notebooks.

| Report item | Notebook | Cells |
|---|---|---|
| Rule-building experiments (window/hop scaling, hop count, placement top vs. interleaved, $\Delta = 16$ runs) | `cis6200_exp_CDE` | 12–36 |
| Local layers: double, then add $r$ (Exp. G) | `cis6200_exp_GH` | 17, 24 |
| Local layers trained alone (e.g. 8L W8 reaches 12 hops) | `cis6200_local_capacity`; re-run in `cis6200_local_used` cell 12 | — |
| Unseen-setup grid, seed 0 (k-hop) | `cis6200_rules_together` | — |
| Unseen-setup grid, seeds 1–2 (k-hop and VT); Table 1 (exact 64% / 42% vs. 39% / 36%, avg. error) | `cis6200_grid_seeds` | 10–20, 44 |
| Prediction error distribution (Appendix) | `cis6200_grid_seeds` | 29, 37; `figures/fig_pred_dist.py` |
| Training fix attempts (hop supervision, pre-training local layers, learning rate) | `cis6200_grid_seeds` | 21–25 |
| Per-layer probes, 8L W8 (Figure 6, "requiring more") | `cis6200_why_gap_heldout` (probes); `cis6200_grid_seeds` cell 31; `figures/fig_rphase.py` | — |
| Probes on 5 more k-hop setups; VT probes | `cis6200_followups` | 8–13 |
| Global layers beyond doubling: head ablation and attention heatmap (4-global-layer model) | `cis6200_followups` | 4–7, 20 |
| Beyond doubling with local layers (2L W32 + 3G reaches 32 hops) | `cis6200_beyond_construction` | 10, 18 |
| Ranking under a fixed budget, k-hop (same FLOPs, same depth) | `cis6200_iso_compute_v2` | 16–18 |
| Ranking under a fixed budget, VT | `cis6200_iso_compute_v2` | 33–36 |
| Figure 1 (budget figure) | `figures/fig_budget.py` (reads `results/iso_compute_v3.csv`, `results/iso_vt_K24_result.csv`) | — |
| VT pick across 3 seeds; long-hop test for the untrainable VT pick | `cis6200_followups` | 14–17 |
| Placement: global layers first | `cis6200_placement_bottom` | 9, 12; `figures/fig_placement.py` |
| Hop length distributions | `figures/fig_hop_lengths.py` (same generators as the notebooks) | — |

`notebooks/extra/` holds exploratory notebooks that are not used in the report.

## Figure scripts

Each script in `figures/` makes one report figure. `fig_budget.py`, `fig_pred_dist.py` and `fig_placement.py` read result CSVs (from Drive or the working folder). `fig_rphase.py` and `fig_local_phases.py` contain the numbers copied from the notebook outputs listed above. `fig_hop_lengths.py` regenerates the data and needs no GPU.

## Requirements

Python 3.10+, `torch`, `numpy`, `pandas`, `matplotlib` (see `requirements.txt`). The notebooks expect Google Colab and Google Drive.
