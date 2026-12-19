# TMANTR

MATLAB implementation and **V12 ten-seed experimental results** for image clustering. The [published measurements](published/) come from the six-dataset retest. Local computations write to `results/`, which Git ignores.

## Review the reported results without retraining

- [All methods and metrics, including wall-clock times](published/final_summary_routeA_10seed/comparison_10seed_all.csv)
- [Paired comparisons](published/final_summary_routeA_10seed/wilcoxon_10seed_all.csv) and [exact ACC tests, multiplicity corrections and Friedman statistics](published/final_summary_routeA_10seed/statistical_tests_summary.json)
- [TMANTR runs, ablations, parameter sweeps and convergence histories](published/routeA_10seed/)
- [Nine baseline methods, selected configurations and individual runs](published/baselines_10seed/)

Run the commands below in a terminal. Tested with Python 3.13.9. Use a clean environment.

```sh
git clone https://github.com/weizhengyang-web/TMANTR.git
cd TMANTR
python -m pip install -r requirements.txt
python analysis/verify_v12.py
python analysis/plot_section5_subfigures.py --published
```

No MATLAB or images are needed for these checks. The verifier groups observations by seed, recomputes statistics into `results/audit_published/` and compares them with the rounded [reference cells](configs/reference_tables.json). The expected last line is `468/468 published cells match. Historical timings checked: True`. Training and statistical estimation never read reference cells. The plotting command writes 34 PDF and PNG panels for Figs. 6–11 and 14 to `results/published_panels/`. Figs. 12 and 13 require sample-level embeddings and graphs from a new run.

| Paper | Source within each dataset directory |
| --- | --- |
| Table 3 | `best_config.json` and [locked settings](configs/tmantr.json) |
| Tables 4–7 | Variant A of `ablation_AG_10seed_runs.csv` and the nine baseline `*_runs.csv` files |
| Table 8 and Tables 9–12 | A–G definitions in [run_routeA_followup.m](matlab/run_routeA_followup.m), the corresponding runs and paired differences |
| Table 13 | `friedman` in the statistical summary |
| Figs. 6–9 | Fixed-scalar runs, method timings, rank sweeps and ablations |
| Figs. 10–11 | `winner_artifacts/history_s1.csv` through `history_s10.csv` |
| Figs. 12–13 | Seed 1 model and MATLAB t-SNE coordinates generated locally |
| Fig. 14 | Mean Friedman ranks and Holm-adjusted permutation tests |

Each dataset has 10 seeds for each of 9 baselines and 7 variants (A is the complete model). The archive also contains the fixed-scalar control, both rank orientations, the eight search stages and separate one-parameter sensitivity sweeps. Candidate evaluations and sensitivity runs can share settings. They are not additional independent replicates.

ACC, NMI and ARI are percentages. SD uses the sample denominator. Table 7 uses complete-model execution time and baseline training plus evaluation time, excluding tuning. The paired ACC tests use integer differences in correctly matched sample counts, remove zeros and enumerate all signs with midranks for ties. The 54 baseline comparisons and 36 ablation comparisons form separate families. Table 12 stars use nominal two-sided p values. Friedman permutation tests use 99,999 permutations with seed 42.

## Train TMANTR

Use MATLAB R2024a and the [dataset preparation instructions](data/README.md). Put the six MAT files in `data/` or specify an external data directory. [Dataset metadata and SHA-256 values](configs/datasets.json) identify the original files. A re-saved MAT container can have a different checksum. Preserve sample order, preprocessing and labels. COIL100 denotes objects 1–20. Images, sample-level labels and learned models are excluded from the archive.

Run from the repository root in MATLAB.

```matlab
addpath('matlab');
smoke_tmantr();                     % synthetic tensors, no data files
metrics = run_tmantr('Yale');       % seeds 1 through 10
disp(mean(metrics{:,3:5},1));
% Optional, all six datasets with strict file hashes
% metrics = run_tmantr('all','data','results/main',1:10,true);
```

| Dataset | ACC | NMI | ARI |
| --- | ---: | ---: | ---: |
| Yale | 48.97 | 54.30 | 27.25 |
| ORL | 84.35 | 93.58 | 80.19 |
| GT | 77.27 | 88.73 | 63.99 |
| Faces94 | 98.04 | 98.85 | 97.28 |
| COIL20 | 84.90 | 95.30 | 81.94 |
| COIL100_first20 | 96.65 | 97.13 | 93.97 |

## Run the full benchmark locally

Use Statistics and Machine Learning Toolbox for sampling and t-SNE. Image Processing Toolbox is required for COIL100 preparation. Parallel Computing Toolbox is optional for multiple workers. To obtain the R-CDC and N-DSC dependencies, run in a terminal from the repository root.

```sh
git clone https://github.com/happyduck-313/R-CDC-and-N-DSC.git third_party/R-CDC-and-N-DSC
git -C third_party/R-CDC-and-N-DSC checkout 7dac444a4a90dbe5d62f4d826ac03de300d79413
```

The runner creates local wrappers for balanced random nonempty initial assignments and suppresses upstream CSV side effects. It leaves the dependency source unchanged. The seven representation-based evaluations use the squared-Euclidean litekmeans procedure implemented in `tm_cluster.m` with 200 starts and at most 1,000 iterations.

Choose one mode in a clean checkout. Large datasets can take many hours. The last numeric argument is the worker count. Repeating the same command resumes cached jobs. Use a separate checkout after changing the code, mode, data or settings.

```matlab
addpath('matlab');
reproduce_v12('all','locked',1);
% Alternatively, include parameter selection for TMANTR and all tuned baselines
% reproduce_v12('all','search',6);
% Optional additional one-parameter sweeps after either mode
% run_param_sensitivity_1d();
```

The locked mode uses [TMANTR](configs/tmantr.json) and [baseline](configs/baselines.json) settings directly. Both modes run A–G, the fixed-scalar control, rank and initialization-budget sensitivity, all nine baselines and the seed-1 embedding step. Use a dataset name in place of `all` for a partial run. The statistical scripts require all six datasets.

The search uses seeds 1–5 for Yale and 1–3 for ORL with 60 iterations, then 1–2 with 40 iterations for the other four datasets during stages 1–6. The effective-degree ratio filter of 0.25 applies to Yale and ORL. The three 1,440-image datasets use the wider nu and gamma grids. Stage 7 evaluates eight candidates on seeds 1–10 with up to 100 iterations. Selection uses mean ACC with NMI and ARI tie breaks. These are label-informed benchmark comparisons on the same seeds used for evaluation. Stage 8 varies the initialization budget separately. Tuned baselines screen on seeds 1–3.

After all datasets finish, run in a terminal.

```sh
python analysis/verify_v12.py --fresh
python analysis/plot_section5_subfigures.py
```

The fresh check reports mismatches and exits nonzero on differences. It checks 408 cells and excludes hardware-dependent timings. It writes summaries to `results/final_summary_routeA_10seed/`. Plot panels go to `results/figures_routeA_10seed/panels/`.

**Validation scope.** All 468 archived cells were checked. On the reference Yale input, the complete model matched all ten initial and final label vectors. All seven ablations and eight of nine baselines matched the archived seed-level ACC, NMI and ARI. The current accelerated AGRNTR implementation gave mean Yale ACC 41.03% versus 39.82% in the archived run. The cause remains unresolved. Keep this distinction when interpreting fresh comparisons and ranks. End-to-end retraining on the other five datasets has not been independently verified.
