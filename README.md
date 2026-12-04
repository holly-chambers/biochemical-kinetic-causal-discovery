# biochemical-kinetic-causal-discovery

Code to simulate time series data from biochemical kinetics models, run temporal causal discovery on the simulated trajectories, and evaluate the inferred networks against the known ground truth, including against sparsity-matched random networks and for the recovery of edges that indicate hidden (unobserved) nodes.

Accompanies the preprint 'Benchmarking temporal causal discovery for fully and partially observed biochemical kinetic models', available at: https://www.biorxiv.org/content/10.64898/2026.11.12.766185v1

## Workflow

```
1. Simulate trajectories           generate_trajectories.jl
            │
2. Causal discovery                trajectories_to_tmiic.R        (tMIIC)
                                   trajectories_to_tigramite.py   (PCMCI+, PC, LPCMCI, SVARFCI)
            │
3. Random baselines                generate_random_edge_summaries.R
            │
4. Collect results                 process_results.py
            │
5. Hidden-node indicators          hidden_node_indicator_summary.py
```

Step 2 also evaluates each inferred network against the ground truth (`evaluation_result.csv`).

## Repository contents

All code is in `code/`.

| File | Purpose |
|---|---|
| `generate_trajectories.jl` | Simulates a reaction network as a chemical Langevin (SDE) model, either nonlinear or linearised about its steady state, with optional extrinsic noise. |
| `trajectories_to_tmiic.R` | Runs tMIIC on a trajectory and evaluates the inferred network. |
| `tmiic_utilities.R` | Functions shared by the R scripts: running tMIIC, random network generation and network evaluation. |
| `trajectories_to_tigramite.py` | Runs PCMCI+, PC, LPCMCI or SVARFCI (via tigramite) on a trajectory and evaluates the inferred network. |
| `svarfci.py` | SVAR-FCI implementation from the Tigramite repository (see [Third-party code](#third-party-code)). |
| `generate_random_edge_summaries.R` | Generates random networks matching the sparsity of each inferred network (from any method) and evaluates them against the ground truth. |
| `process_results.py` | Collects `evaluation_result.csv` (and optionally edge summaries, parameters and random baseline metrics) from many runs into a single table. |
| `hidden_node_indicator_summary.py` | Summarises how well inferred networks, and their random baselines, recover the edges that indicate hidden nodes. |
| `special_case_dag_to_pag.py` | Builds the ground-truth lagged adjacency matrix of the observed variables when some variables are hidden, from the sparsity pattern of the Jacobian. |
| `network_plotter.py` | Plotting functions for inferred and ground-truth networks. |

## Requirements

**Julia**: `ArgParse`, `CSV`, `DataFrames`, `DifferentialEquations`, `Distributions`, `ForwardDiff`, `NLsolve` (plus the standard libraries `LinearAlgebra` and `Random`).

**R**: `argparser`, `tidyverse`, `miic`, and `pcalg` for `generate_random_edge_summaries.R` (`pcalg` depends on the Bioconductor packages `graph` and `RBGL`).

**Python**: `numpy`, `pandas`, `tigramite` (version 5 or later), `matplotlib`, `seaborn`, `networkx`. The GPDC and GPDCtorch independence tests need tigramite's optional dependencies (`dcor`, and `torch` with `gpytorch` for GPDCtorch).

## Inputs

A model is described by three CSV files without headers:

| File | Contents |
|---|---|
| `x` | Variable (species) names, one per line. |
| `S` | Stoichiometry matrix: one row per variable, one column per reaction, integer entries. |
| `f` | Propensity functions, one per line, in the same order as the columns of `S`. Expressions are written in Julia syntax using the variable names from `x` and the parameter names, e.g. `k1*X1*X2`. |

Parameter values are given as a CSV with a header row of parameter names and a single row of values (`--params`). Alternatively, `--generate_params true` draws log-uniform random parameters in [0.1, 10], seeded by the experiment number; this is implemented for the `massaction`, `mmrev` and `mmirrev` models only.

The evaluation scripts also need ground-truth adjacency matrices (see [Adjacency matrices](#adjacency-matrices)), stored as `<true_adjmat_dir>/<model>_<hidden>.csv`, or `<model>_extrinsic_<var1><var2>_<hidden>.csv` for runs with extrinsic noise.

Examples for all of these files can be found in the `example` folder.

## Usage

The commands below use the input files in `example/inputs/massaction/` and write results following the layout described in [Directory layout](#directory-layout).

### 1. Simulate trajectories

```bash
julia code/generate_trajectories.jl \
    --S example/inputs/massaction/S_massaction.csv \
    --f example/inputs/massaction/f_massaction.csv \
    --x example/inputs/massaction/x_massaction.csv \
    --modelname massaction \
    --generate_params true \
    --exp 1 \
    --seed 1 \
    --vol 10000 \
    --samprate 0.1 \
    --M 100000 \
    --nonnegative true \
    --output results/massaction/nonlinear_zeroboundary/vol_10000/samp_1e-01/exp_1/seed_1
```

This writes `trajectory_<exp>.csv` to `--output`, and `parameters.csv` and `steady_state.csv` to its parent directory. Main options:

| Option | Meaning |
|---|---|
| `--vol` | System volume where the noise amplitude scales as 1/√vol. A leading `0` is read as a decimal point (`05` = 0.5). |
| `--samprate`, `--M` | Time between saved samples, and number of samples. |
| `--solveat` | Euler–Maruyama time step (default 1e-5). |
| `--linearised` | Option to simulate the model linearised about its steady state. |
| `--nonnegative` | Nonlinear model only: set any negative concentration to zero after each step. |
| `--extrinsic_noise` | `var1,var2,amplitude,coupling`: adds a shared white noise term, `coupling × N(0, amplitude)`, to `var1` and `var2`. The noise is saved as an extra column `L`. |
| `--steady_state`, `--initial_conditions` | Optional CSVs (one value per line) to use instead of the computed steady state. |

### 2. Causal discovery

**tMIIC**

```bash
Rscript code/trajectories_to_tmiic.R \
    --x example/inputs/massaction/x_massaction.csv \
    --modelname massaction \
    --exp 1 \
    --hidden X3 \
    --layers 3 \
    --delta_t 1 \
    --M_input 10000 \
    --true-adjmat example/inputs/massaction/true_adjmats \
    --output results/massaction/nonlinear_zeroboundary/vol_10000/samp_1e-01/exp_1/seed_1
```

`--output` is the directory containing `trajectory_<exp>.csv`. Results are written to `<output>/tMIIC/<hidden>/<layers>_layers_deltat_<delta_t>/<M_input>/`:

- `adjmat_<exp>.csv`: inferred adjacency matrix.
- `edge_summary_<exp>.csv`: tMIIC edge summary.
- `orientations_prob_<exp>.csv`: orientation probabilities.
- `evaluation_result.csv`: confusion matrix and metrics against the ground truth, edge counts and run time.

`--hidden` takes a comma-separated list of variables to remove before inference (omit it to use all variables). `--M_input` sets how many samples are used (default: the whole trajectory). `--n_threads` sets the number of threads tMIIC uses (default 24).

**tigramite methods**

```bash
python code/trajectories_to_tigramite.py \
    --x example/inputs/massaction/x_massaction.csv \
    --modelname massaction \
    --vol 10000 \
    --exp 1 \
    --linearised FALSE \
    --samprate 0.1 \
    --hidden X3 \
    --layers 3 \
    --delta_t 1 \
    --M_input 10000 \
    --method LPCMCI \
    --kernel GPDCtorch \
    --k 4 \
    --alpha 0.01 \
    --true-adjmat example/inputs/massaction/true_adjmats \
    --output results/massaction/nonlinear_zeroboundary/vol_10000/samp_1e-01/exp_1/seed_1
```

`--method` is one of `PCMCI+`, `PC`, `LPCMCI`, `SVARFCI`; `--kernel` is one of `ParCorr`, `GPDC`, `GPDCtorch`, `CMIknn`; `--k` is the number of preliminary iterations for LPCMCI. Results (`adjmat_<exp>.csv`, `edge_summary_<exp>.csv`, `evaluation_result.csv`) are written to `<output>/<method>/<kernel>/k<k>/<hidden>/<layers>_layers_deltat_<delta_t>/<M_input>/`.

### 3. Random baselines

```bash
Rscript code/generate_random_edge_summaries.R \
    --x example/inputs/massaction/x_massaction_X3.csv \
    --true_adjmat example/inputs/massaction/true_adjmats/massaction_X3.csv \
    --exp_config exp_config.csv \
    --base_dir results \
    --output_dir results \
    --model massaction \
    --lin nonlinear_zeroboundary \
    --vol vol_10000 \
    --seed 1 \
    --methods tMIIC,LPCMCI/GPDCtorch/k4 \
    --hidden X3 \
    --traj_lens 1000,10000 \
    --n_random 100 \
    --save_edgesummaries TRUE
```

For every inferred network found under `--base_dir`, this generates `--n_random` random networks with the same sparsity, evaluates them against the ground truth (`--true_adjmat`, a single file), and writes `random_baseline_metrics_<exp>.csv` (and, optionally, `edge_summary_<exp>_rand<k>.csv` and `adjmat_<exp>_rand<k>.csv`) to the matching directory under `--output_dir`. `--output_dir` must be given. `--x` lists the observed variables (hidden variables excluded). `--exp_config` is a CSV with columns `exp,samprate,layers`. `--seed` is the seed of the simulated trajectory (it selects the `seed_<seed>` directory), while `--random_seed` (default 1) seeds the random network generation, so a run with the same arguments generates the same random networks.

How the sparsity is matched is set by `--time_collapse_sparsity`:

| Option | Random network |
|---|---|
| `option1` | A single time-collapsed network (one edge per ordered pair of variables) with the overall time-collapsed sparsity. |
| `option2` (default) | Separate sparsity for contemporaneous (lag 0) and Markovian (lag 1) edges. Delayed edges (lag ≥ 2) are time-collapsed so that the sparsity counts each source → target pair once over all lags ≥ 2, and random delayed edges are placed at lag 2. |
| `option3` | Separate sparsity for contemporaneous, Markovian and delayed edges, with delayed edges spread over all lags ≥ 2. |

With `option2` and `option3`, the fraction of bidirected contemporaneous edges is also matched, and the remaining contemporaneous edges are converted to their equivalence class (CPDAG) with `pcalg`.

### 4. Collect results

```bash
python code/process_results.py \
    --output results \
    --modelnames massaction \
    --linearisations nonlinear_zeroboundary \
    --volumes vol_10000 \
    --exp_config exp_config.csv \
    --seeds 1 \
    --methods tMIIC LPCMCI/GPDCtorch/k4 \
    --hidden X3 \
    --M 1000 10000 \
    --edgesum \
    --savename massaction_X3
```

This collects every matching `evaluation_result.csv` into `<output>/<savename>_evaluation_results.csv`. With `--edgesum`, each inferred edge is added as a column (`<x>-<y>_ort_inferred`), which step 5 uses. With `--random_baseline`, the random baseline metrics from step 3 are collected instead. `--params` adds the model parameters to each row.

### 5. Hidden-node indicator edges

```bash
python code/hidden_node_indicator_summary.py \
    --evaluation_results results/massaction_X3_evaluation_results.csv \
    --isolated_adjmat example/inputs/massaction/true_adjmats/massaction_X3_isolated_subnet.csv \
    --hidden_adjmat example/inputs/massaction/true_adjmats/massaction_X3.csv \
    --node_names example/inputs/massaction/x_massaction_X3.csv \
    --lin nonlinear_zeroboundary \
    --samprates samp_1e-01 \
    --lay 3_layers_deltat_1 \
    --hidden X3 \
    --random_base_dir results \
    --model massaction \
    --vol vol_10000 \
    --methods tMIIC LPCMCI/GPDCtorch/k4 \
    --tls 1000 10000 \
    --exps 1 \
    --seeds 1 \
    --output results/massaction_X3_hidden_indicators.csv
```

Indicator edges are additional edges of the ground truth with the hidden variables marginalised (`--hidden_adjmat`) that are absent from the ground truth of the observed subnetwork on its own (`--isolated_adjmat`). They are split into instantaneous (lag 0) and delayed (lag ≥ `--delay_threshold`, default 2) edges. 

Instantaneous edges are counted once per unordered pair of variables, and delayed edges once per source → target pair over all such lags, for both true and false positives. The output gives, for each group in `--group_cols` (default `model method tl hidden`), the mean and standard deviation of the recall and precision of these edges, and the proportion of networks with false positives. 

Random baselines (from step 3, run with `--save_edgesummaries TRUE`) are included when `--random_base_dir` is given and appear with method `Random_<method>`. They are loaded for every combination of `--methods`, `--samprates`, `--tls`, `--exps` and `--seeds`.

## Example

`example/` contains the inputs and job scripts for one complete analysis of the five-variable mass-action model `massaction`. The model is simulated as a nonlinear chemical Langevin model with a zero boundary, and causal discovery is run with all variables observed and with `X3` hidden.

### Model and inputs

X1, X2 and X3 are produced at constant rates (`b1`–`b3`) and form two complexes, X1 + X2 → X12 (`k1`) and X2 + X3 → X23 (`k2`). All five species are degraded at first-order rates (`d1`, `d2`, `d3`, `d12`, `d23`).

| File in `example/inputs/massaction/` | Contents |
|---|---|
| `S_massaction.csv`, `f_massaction.csv`, `x_massaction.csv` | Stoichiometry matrix, propensity functions and variable names (`X1, X12, X2, X23, X3`). |
| `x_massaction_X3.csv` | The observed variables when `X3` is hidden. |
| `params_massaction.csv` | The parameter names. |
| `true_adjmats/massaction_full.csv` | Ground truth with all variables observed (2 layers). |
| `true_adjmats/massaction_X3.csv` | Ground truth with `X3` marginalised (3 layers). |
| `true_adjmats/massaction_X3_isolated_subnet.csv` | Ground truth of the observed subnetwork (`X1, X12, X2, X23`) on its own, without `X3` (3 layers, no lag 2 edges). Used with `massaction_X3.csv` to find the hidden-node indicator edges in step 5. |

### Scripts

The scripts are written for a PBS cluster and are to be run in this order from the repository root:

| Script | What it does |
|---|---|
| `massaction_nonlin_nonneg.pbs` | Array job. For each experiment it draws a random parameter set (seeded by the experiment number), simulates a trajectory of 100,000 samples (volume 10,000, $\Delta \tau =$ 1e-5, `--nonnegative true`) and runs tMIIC on its first M samples for M = 10 to 100,000. In this example, tMIIC is run twice for each M: with all variables observed and 2 layers, and with `X3` hidden and 3 layers. Existing trajectories are not simulated again. |
| `massaction_nonlin_nonneg_tgr.pbs` | Array job. Runs PCMCI+ (GPDCtorch) with all variables observed and 2 layers, and LPCMCI (GPDCtorch, k = 4) with `X3` hidden and 3 layers, for M = 10 to 1,000. Runs whose `adjmat_<exp>.csv` already exists are skipped. Once a run takes longer than 30 minutes, the longer trajectories are not attempted. |
| `massaction_nonlin_nonneg_random.pbs` | Array job (step 3). Runs `generate_random_edge_summaries.R` with `option2` to generate 100 random networks matching the sparsity of each inferred network: tMIIC and PCMCI+ with all variables observed, and tMIIC and LPCMCI with `X3` hidden. Each task covers one sampling interval and one hidden setting. Writes `random_baseline_metrics_<exp>.csv` next to each inferred network, and, for `X3` hidden, the random edge summaries used in step 5. |
| `evaluation_massaction_nonlin_nonneg.pbs` | Runs `process_results.py` (step 4) twice, writing two tables to `<DIR_PATH>/data/five_node_models/`. The first, with `--params --edgesum`, collects every `evaluation_result.csv` into `massaction_nonlin_nonneg_vol10000_evaluation_results.csv`. The second, with `--params --random_baseline`, collects the random baseline metrics into `massaction_nonlin_nonneg_vol10000_random_evaluation_results.csv`, with one row per random network and methods labelled `Random_<method>`. |
| `massaction_nonlin_nonneg_hidden_indicators.pbs` | Runs `hidden_node_indicator_summary.py` (step 5) on the main results table and the random edge summaries from `massaction_nonlin_nonneg_random.pbs`, for `X3` hidden. Writes `massaction_nonlin_nonneg_vol10000_hidden_indicators.csv`, with the recall and precision of the hidden-node indicator edges for each method (tMIIC, LPCMCI and their random baselines), sampling interval and trajectory length. |

The example covers experiments 1–100 at sampling intervals 0.001, 0.01 and 0.1. Results are written under `<DIR_PATH>/data/five_node_models/massaction/nonlinear_zeroboundary/vol_10000/samp_<samprate>/exp_<exp>/seed_1/`, following the [directory layout](#directory-layout).

### Before running

- Set `DIR_PATH` in each script to the repository root, and `JULIA_PATH` to a Julia project with the required packages.
- Replace the `module load` lines and the Python and R environment lines (`source .../bin/activate`, `conda activate`) with the ones for your system.
- Create the log directories: `mkdir -p outputs/trajectory_generation outputs/random_baselines outputs/evaluation outputs/hidden_indicators`.

Submit each script with `qsub example/<script>.pbs`. The random baseline script needs the results of both causal discovery scripts, the evaluation script needs all three, and the hidden-node indicator script needs the evaluation script's main table and the random baselines. 

## Directory layout

The analysis scripts locate results using this layout:

```
<base_dir>/<model>/<lin>/<vol>/<samp>/exp_<exp>/
    parameters.csv, steady_state.csv
    seed_<seed>/[ext_param_<coupling>/]
        trajectory_<exp>.csv
        tMIIC/<hidden>/<layers>_layers_deltat_<delta_t>/<M>/
        <method>/<kernel>/k<k>/<hidden>/<layers>_layers_deltat_<delta_t>/<M>/
```

- `<lin>` and `<vol>` are labels chosen when simulating, e.g. `nonlinear_zeroboundary` and `vol_10000`.
- `<samp>` is the sampling interval in the form `samp_1e-01`.
- `<hidden>` is `full` when no variables are hidden; otherwise it is the hidden variable names joined with `_`.
- `ext_param_<coupling>` is only present for runs with extrinsic noise.

## Adjacency matrices

Networks are stored as lagged adjacency matrices of size (n × L)², where n is the number of variables and L the number of time layers. Rows and columns are ordered by layer, `X1_lag0 … Xn_lag0, X1_lag1 … Xn_lag1, …`. Entries are:

| Value | Edge |
|---|---|
| 0 | none |
| 1 | undirected (or orientation unresolved) |
| 2 / −2 | directed: for an edge i → j, entry [i, j] = 2 and [j, i] = −2 |
| 6 | bidirected (i ↔ j, indicating a latent confounder) |

Lagged edges always point forward in time. Evaluation uses the contemporaneous block (upper triangle) and the lag 0 rows of the lagged blocks.

## Evaluation metrics

Each possible edge is classified as a true positive (TP), true negative (TN), false positive (FP), false negative (FN) or misoriented (MO: an edge is present in both networks but with a different orientation). Precision and recall are reported for the oriented network (precision = TP / (TP + FP + MO), recall = TP / (TP + FN)) and for the skeleton, ignoring orientation (precision = (TP + MO) / (TP + MO + FP), recall = (TP + MO) / (TP + MO + FN)).

The random baseline metrics (`random_baseline_metrics_<exp>.csv`) are also broken down by edge type: instantaneous (`_I`), Markovian (`_M`) and delayed (`_D`), as well as time-collapsed over all lags (`_tc`) and over lags ≥ 2 only (`_D_tc`).

## Third-party code

`code/svarfci.py` is taken from <https://github.com/jakobrunge/neurips2020>, the code accompanying Gerhardus, A. and Runge, J. (2020), *High-recall causal discovery for autocorrelated time series with latent confounders*, NeurIPS 2020. It is distributed under the GNU General Public License v3.0. It has been modified in one place (lines 67–69) to read the number of variables and samples from the tigramite 5 `DataFrame` interface.
