# Vaccinating a Network You Can't See: code

Code and saved results for the STCS 6701 final project report by Rahul Prajapat (rp3404).

![One village: what the survey saw, the plan on observed ties, and the plan over the full model's posterior](ideas/figures/village-picture.png)

*One village with 10% of households interviewed and doses for 10%. Larger dots have more ties. Left: the interviewed households (dark) and the ties they reveal. Middle and right: the true network (grey) and the households each plan vaccinates. Regret is 0 for a plan as good as knowing the whole network, and 1 for no better than no doses.*

## Quick start

```
pip install -r requirements.txt
python reproduce_tables.py
```

`reproduce_tables.py` rebuilds Tables 1 and 2, the numbers in Figure 4 and Section 5.3, and the appendix baselines from the saved results. It takes a few seconds and needs no data download.

## Names

The code uses short names from development.

| In the code | In the report |
|---|---|
| M3 | simpler model |
| M4 | full model |
| M4-plug | full model, posterior means |
| em, EM-draw | household sociability model (EM) |
| reg-seen | linear regression |
| observed | observed ties only |
| acq-ask | acquaintance immunisation |
| rep 0, rep 1 | the two random surveys per village |

Comments that mention `ideas/spec-*.md` refer to planning notes that are not included.

## Where things are

All paths are under `code/safe_dyn/`.

| Part of the report | Files |
|---|---|
| Data loading, features | `villages/eda.py`, `villages/vmodel.py`, `villages/features.py` |
| Outbreak simulation, greedy planner | `cascade/common.py`, `budget/run_budget.py` |
| Simpler model (MAP, VI, NUTS) | `budget/m3.py` |
| Full model (NUTS) | `budget/m4.py`; MAP and posterior means in `budget/m4_fill.py` |
| Table 1, Figure 3 | `budget/survey_share.py`, `budget/m4_fill.py`, `budget/nonbayes_baselines.py` |
| Figure 4 (parts of the model) | `budget/ablation.py` |
| Number of ties on the true network | `budget/degree_oracle.py` |
| Table 2 (safety target) | `budget/safety_m3.py`, `budget/m4.py`, `budget/m4_fill.py`, `budget/em_safety.py`, `budget/fixed_k_safety.py` |
| Figure 5 (model checks), tuning | `budget/hyper.py`, `budget/m4_tune.py` |
| Figure 6 (choosing whom to interview) | `budget/adaptive.py`, `budget/m4_adaptive.py` |
| Bias or misfit (simulated villages) | `budget/synth_adaptive.py` |
| Thompson sampling, knowledge gradient | `budget/m4_thompson.py`, `budget/lookahead.py` |
| Hub-first with EM and regression | `budget/em_adaptive.py` |
| Neural tie models | `budget/household_nn.py`, `budget/household_gnn.py` |
| How the hierarchy was chosen | `budget/between_village_spread.py` |
| Figures | `budget/plots_poster.py`, `budget/plot_village_picture.py`, `budget/plot_plate_m4.py` |

Saved results are in `budget/results/<experiment>/`: `summary.json` has the averages, and `jobs*.jsonl` has one line per village and survey (included only where the tables and figures need it). `prereg.json`, where present, is the plan written before that experiment was run. The chart values in Figure 5 are typed into `plots_poster.py` from `results/hyper/`.

## Data

The village networks are from Banerjee, Chandrasekhar, Duflo and Jackson (2013), "The Diffusion of Microfinance", *Science* 341. They are not included here. To rerun experiments:

1. Download `IndianVillagesDataFiles.zip` from https://web.stanford.edu/~jacksonm/Data.html
2. Unzip it so that this folder exists: `data/raw/karnataka/2010-0760_Data/Data/Raw_csv/`

## Rerunning

A short check that uses the raw data and one saved file (about 2 minutes on a laptop):

```
cd code/safe_dyn/budget
python degree_oracle.py
```

The main experiments, in order. Each script's header lists its commands.

```
python survey_share.py fit 0 ; python survey_share.py fit 1 ; python survey_share.py jobs
python ablation.py fit 0 ; python ablation.py fit 1 ; python ablation.py jobs
python m4.py fit 0 full ; python m4.py fit 1 full ; python m4.py jobs full
python m4_fill.py fit 0.05 0 ; python m4_fill.py fit 0.05 1 ; python m4_fill.py fit 0.10 0 ; python m4_fill.py fit 0.10 1
python m4_fill.py map <share> <rep>     # for each share 0.05, 0.10, 0.20 and rep 0, 1
python m4_fill.py jobs ; python m4_fill.py summary
python safety_m3.py vifit ; python safety_m3.py jobs ; python safety_m3.py summary
python fixed_k_safety.py
python nonbayes_baselines.py
```

- One fit of the full model on the 20% surveys takes about 14 minutes; the whole set takes many hours.
- Planning jobs already listed in a `jobs*.jsonl` file are skipped. To redo an experiment, first move its folder in `results/` somewhere else. Fits and summaries overwrite the saved files.
- Later scripts read earlier ones' fits. The fits are not included, to keep the download small, so run each script's `fit` step before its `jobs` step, in the order above.
- Random seeds are fixed.
