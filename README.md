# The Charge–Monopole System

Electromagnetic Theory — numerical simulations and evaluation of large language models. The simulations use the assigned parameter N = 76.

## Reproduce the seven simulation figures

Install Python 3. Open a terminal in the repository directory and run:

```sh
python -m pip install -r requirements.txt
python simulation_a.py --N 76 --out figures
python simulation_b.py --out figures
```

Simulation A generates `trajectory_cone.png`, `conservation.png`, `mechanical_momentum.png`, and `convergence.png`. Simulation B generates `b_separation.png`, `b_resolution.png`, and `b_cutoff.png`. The existing figures are included in `figures/`. The scripts may also write numerical data files. Results can vary at floating-point roundoff level across software versions.

Additional validation:

```sh
python limiting_cases.py
python sycophancy_check.py
```

## Interactive Jupyter Notebook

```sh
python -m notebook
```

Open `Monopole_Simulations_A_B_N76.ipynb` and choose Run → Run All Cells. The notebook contains both simulations, mathematical explanations, code, tables, and an interactive 3D trajectory. GitHub's notebook preview may not render the interactive animation; execute locally in Jupyter to use it.

## LLM evaluation and disclosure

`trap_runs.csv` records student-reported aggregate counts for 30 trials (five per model and test). `AI_LOG.md` contains the seven supplied experimental links and the results. The exact model versions, dates, individual outcomes, link-to-run associations and project-development conversation link remain unverified or missing. The earlier attribution of the physics-trap excerpts conflicts with the latest counts; attribution remains unresolved.


The academic report is submitted separately; the public repository package excludes the cover and student identification number.
