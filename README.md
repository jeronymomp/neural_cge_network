# Neural IOM: Reading Elasticities from the Weights

Replication code for the paper *Reading Elasticities from the Weights: A Cobb–Douglas Input–Output Neural Network*
(`Paper.tex`).

A **Neural IOM** is a feedforward network whose nodes are Cobb–Douglas production functions,

    y_k = exp(b_k + Σ_i α_ki ln x_i),

so that each layer is linear in logs and the elasticity of the output with respect to every
input is the product of the layer matrices, `A = A^(L) ··· A^(1)` (Property 1 in the paper).
The whole network is therefore a log-linear (constant-elasticity) model; depth organizes the
elasticity structure along production paths but does not enlarge the function class.

## Layout

```
src/functions/
  log_cobb_douglas_act_function.py        Cobb-Douglas layer (Neural IOM node)
  log_cobb_doulgas_neural_network_function.py   Neural IOM wrapper (+ LogSpaceMSELoss)
  neural_network_function.py              FNN wrapper (standardisation embedded in the model)
  training.py                             shared training loop (early stopping, best-state restore)
  data_generator.py                       DGPs of Section 4 and the ground truth (elasticities at means)
  feature_impact.py                       elasticities, attribution summaries and metrics
src/data_simulation/
  run_simulation.py                       Monte Carlo study (5 experiments, Section 4; Exp. 5 = CES)
  summarize.py                            summary CSVs + LaTeX tables (optionally injected into Paper.tex)
  bootstrap_coverage.py                   bootstrap intervals and coverage study (Exp. 1-2, n = 1,000)
  loss_equivalence.py                     Neural IOM to convergence vs NLS / PPML (Remark 3)
  inference_tables.py                     tables of coverage, loss equivalence and PWT
src/empirical_application/Solow/
  solow.py                                Solow application (textbook / augmented)
  solow_converged.py                      Neural IOM trained to convergence on the same splits
  make_tables.py                          LaTeX tables of Section 5
src/empirical_application/PWT/
  labour_share.py                         output elasticity of labour vs labour share (Section 6)
  labour_share_fnn.py                     FNN (autograd) comparator for Section 6
src/empirical_application/pwt_data.xlsx   Penn World Table extract
tests/test_core.py                        unit tests
results/                                  outputs (per-trial CSVs, summaries, tables)
Figures/                                  figures used in the paper
deprecated/                               previous scripts and results (not used by the paper)
```

## Environment

All results were produced with the conda environment `rl` (Python 3.14, PyTorch 2.10, Captum 0.9,
SHAP 0.54). Recreate it with

```bash
conda env create -f environment.yml      # or: pip install -r requirements.txt
```

## Reproducing the paper

Run everything from the repository root:

```bash
python -m pytest -q tests                                              # unit tests (~10 s)

# Section 4 — Monte Carlo (50 trials per experiment; ~25 s per trial per core)
python -m src.data_simulation.run_simulation --experiment all --trials 50 --workers 4
python -m src.data_simulation.bootstrap_coverage --experiments 1 --trials 30 --B 100   # ~25 min
python -m src.data_simulation.bootstrap_coverage --experiments 2 --trials 30 --B 100
python -m src.data_simulation.loss_equivalence --trials 50 --epochs 3000               # ~30 min
python -m src.data_simulation.summarize --inject                       # tables -> Paper.tex

# Section 6 — PWT labour share (~15 min)
python -m src.empirical_application.PWT.labour_share
python -m src.empirical_application.PWT.labour_share_fnn      # adds the FNN row (~20 min)
python -m src.data_simulation.inference_tables --inject                # tables -> Paper.tex

# Section 5 — Solow application (20 random splits per specification)
python -m src.empirical_application.Solow.solow --spec textbook  --seeds 20
python -m src.empirical_application.Solow.solow --spec augmented --seeds 20
python -m src.empirical_application.Solow.solow_converged --spec textbook  --seeds 20
python -m src.empirical_application.Solow.solow_converged --spec augmented --seeds 20
python -m src.empirical_application.Solow.make_tables --inject         # tables -> Paper.tex
```

`run_simulation.py` writes one row per trial and resumes from the trials already stored, so
it can be interrupted and restarted. Each worker uses about 0.4–0.9 GB of RAM; choose
`--workers` accordingly.

## Authors

Jeronymo Marcondes Pinto, PhD — Martha Regina Meira Bianchi, PhD
