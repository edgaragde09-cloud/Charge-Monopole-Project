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

## AI disclosure and experiment records

See [AI_LOG.md](AI_LOG.md) for AI contributions and the three supplied shared links. Their mapping to the three tests is provisional until confirmed. The project-development chat link, model versions, dates and remaining runs are pending. See `trap_runs.csv` for the experimental register. Pending runs are not counted as either successes or failures.

The academic report is submitted separately; the public repository package excludes the cover and student identification number.
