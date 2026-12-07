# Rimmes

Strict real-time human activity recognition from two body-worn accelerometers
(lower back and thigh). Every output at time *t* is computed only from sensor
sampling points recorded before *t*. The recordings are cut into half-open 2 s
windows `[t - 2 s, t)` with one output every 2 s, and six activities are
classified (walking, running, standing, sitting, lying, cycling). The base
classifier is XGBoost on 80 window features; the study adds multi-scale
features and HMM forward filtering.

| Part of the study | Command | Paper |
|---|---|---|
| Data download | `rimmes download` | 2.1 |
| Subject draws and folds | `rimmes split` | 2.2 (Table 2), 2.4, 2.8 |
| Base classifier selection | `rimmes compare-classifiers --config configs/classifier_selection.yaml ...` | 2.4 (Table 3), 2.5 |
| Stage 1 | `rimmes stage1 ...` | 2.8 |
| Stage 2 | `rimmes stage2 ...` | 2.8, 3.1 (Table 4) |
| Stage 3 | `rimmes stage3 ...` | 3.2 (Tables 5 and 6) |
| Stage 4 | `rimmes stage4 ...` | 3.2 (Tables 5 and 6) |
| Figures | `python figures/figure3_timeline.py`, `python figures/figure4_confusion.py` | 3.2 (Figures 3 and 4) |
| Sensitivity analysis | `rimmes compare-classifiers --config configs/sensitivity_analysis.yaml ...` | 3.3 (Table 7) |

Configurations, commands and reports name the schemes as follows:

| Name in the code | Scheme in the paper |
|---|---|
| `xgboost` | XGBoost (base classifier) |
| `multiscale` | XGBoost + multi-scale features |
| `hmm` | XGBoost + HMM |
| `hmm_no_prior` | XGBoost + HMM without prior division |
| `majority_voting` | XGBoost + majority voting |
| `learned_correction` | XGBoost + learned output correction |
| `gait_periodicity` | XGBoost + gait-periodicity features |
| `inclination` | XGBoost + inclination-angle features |
| `class_weighting` | XGBoost + class weighting |
| `hierarchical` | XGBoost + two-stage hierarchical classification |
| `combination` | XGBoost + multi-scale features + HMM (final scheme) |

All method parameters are in `configs/method.yaml`; `data.classes` maps the HARTH
label codes to the six classes (Table 1). The two classifier comparisons differ
only in `configs/classifier_selection.yaml` and `configs/sensitivity_analysis.yaml`.

## Requirements

Linux x86_64 with Python 3.13 and an NVIDIA GPU (CUDA 12.8 driver) for XGBoost
and the deep classifiers; the base classifier selection, stage 2 and the
sensitivity analysis train many models, so a Slurm cluster is recommended.
The figures need the Liberation Serif font.

## Installation

```bash
git clone https://github.com/yanxi-chen0330/Rimmes
cd Rimmes
python3.13 -m venv .venv
source .venv/bin/activate
pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
pip install -e . --no-deps
```

All versions are pinned in `requirements.txt`. The editable install lets the
`rimmes` command find `configs/` and `splits/` in the repository.

## Data

Both datasets are published by the Norwegian University of Science and
Technology in
[ntnu-ai-lab/harth-ml-experiments](https://github.com/ntnu-ai-lab/harth-ml-experiments)
and are not included here:

* HARTH (folder `harth/`): the 31 files `S006.csv` ... `S038.csv`;
* HAR70+ (folder `har70plus/`): the 18 files `501.csv` ... `518.csv`.

```bash
rimmes download
```

places them in `data/harth/` and `data/har70plus/` and checks every file
against the SHA-256 manifests in `splits/`; it stops at the first file that
differs. If you use the data, cite the dataset papers as their authors request:
Logacjov et al. (2021), HARTH: a human activity recognition dataset for machine
learning, *Sensors* 21(23):7853, and Ustad et al. (2023), Validation of an
activity type recognition model classifying daily physical behavior in older
adults: the HAR70+ model, *Sensors* 23(5):2368.

By default every command reads `data/` and writes below `results/`. To use
other locations, copy `configs/paths.example.yaml`, edit it and pass it with
`--paths`.

## Running each part

Each part runs on its own; `splits/` already contains the subject draws and
folds used in the paper. Results go to `results/<part>/`. `rimmes --help` and
`rimmes <command> --help` list the options; `slurm/` has example job scripts.

**Subject draws.** `rimmes split` draws the eight subjects of the base
classifier selection and stage 1 (seed 2026) and the development and testing
sets (seed 20260001) from the 31 HARTH files, writes the folds and manifests
to `results/split/`, and should reproduce `splits/` byte for byte:

```bash
rimmes split
for f in eight_subjects.json split.json folds.json final_folds.json development.sha256 test.sha256; do
  cmp splits/$f results/split/$f
done
```

**Base classifier selection and sensitivity analysis.** One fold trains one
classifier for one held-out subject; `aggregate` scores all folds and ranks
the classifiers:

```bash
C=configs/classifier_selection.yaml        # or configs/sensitivity_analysis.yaml
for s in $(rimmes compare-classifiers --config $C subjects); do
  for c in logistic_regression rbf_svm random_forest xgboost cnn lstm gru; do
    rimmes compare-classifiers --config $C fold --classifier $c --holdout $s
  done
done
rimmes compare-classifiers --config $C aggregate
```

**Stage 1.** The `xgboost` fold gives XGBoost and XGBoost + HMM, the
`multiscale` fold XGBoost + multi-scale features:

```bash
for s in $(rimmes stage1 subjects); do
  rimmes stage1 fold --scheme xgboost --holdout $s
  rimmes stage1 fold --scheme multiscale --holdout $s
done
rimmes stage1 aggregate
```

**Stage 2.** Each development subject has seven tasks (`probabilities`, then
`postprocessing`; `multiscale`, `gait_periodicity`, `inclination`,
`class_weighting`, `hierarchical` in any order). After all of them,
`rimmes stage2 aggregate` applies the combination rule and writes the
combination plan; the `combination` task of every subject follows, and
`rimmes stage2 aggregate --final` applies the final-choice rule. Run all tasks on
the same GPU model: the audit of `postprocessing` re-predicts the XGBoost model of
`probabilities` and must reproduce its stored outputs bit for bit.

```bash
rimmes stage2 task --task probabilities --holdout S006   # and so on for every task and subject
slurm/stage2_submit.sh                                    # submits all of them
rimmes stage2 aggregate
slurm/stage2_submit.sh combination
rimmes stage2 aggregate --final
```

**Stage 3** uses the final scheme chosen in stage 2 (XGBoost + multi-scale
features + HMM), recorded in `records/stage2_selection.json`; every step of
stages 3 and 4 checks this record and, if you ran stage 2, that
`results/stage2/development_report.json` agrees with it. The SHA-256 of the
record is written into the header of the models (trained in stage 3 only), the
headers of the prediction files of both stages and the metadata of both JSON
reports. Stage 3 trains on the development subjects and reads the testing
subjects only in `predict`.
**Stage 4** needs the models of stage 3:

```bash
rimmes stage3 train && rimmes stage3 predict && rimmes stage3 report
rimmes stage4 predict && rimmes stage4 report
```

**Figures 3 and 4** are drawn from the outputs of stages 3 and 4 (both scripts
take `--paths`; `--out` sets another output path):

```bash
python figures/figure3_timeline.py     # results/figures/Figure3.{png,pdf}, testing subject S008
python figures/figure4_confusion.py    # results/figures/Figure4.{png,pdf}
```

## Outputs

| Folder in `results/` | Contents |
|---|---|
| `split/` | subject draws, folds and data manifests (to compare with `splits/`) |
| `classifier_selection/` | `folds/<classifier>/<subject>.pkl`; `report/classifier_selection_report.{json,md}` (Table 3) |
| `stage1/` | `folds/<scheme>/<subject>.pkl`; `report/stage1_report.{json,md}` |
| `stage2/` | `tasks/<task>/<subject>.pkl`; `single_method_report.json`, `combination_plan.json`, `development_report.json` (Table 4) |
| `stage3/` | `models/`, `predictions/<subject>.pkl`; `report/final_report.{json,md}` (HARTH rows of Tables 5 and 6; Figures 3 and 4) |
| `stage4/` | `predictions/<subject>.pkl`; `report/external_report.{json,md}` (HAR70+ rows of Tables 5 and 6; Figure 4) |
| `sensitivity_analysis/` | `folds/<classifier>/<subject>.pkl`; `report/sensitivity_analysis_report.{json,md}` (Table 7) |
| `figures/` | `Figure3.{png,pdf}`, `Figure4.{png,pdf}` |

The JSON reports hold every per-subject value, difference and interval; the
Markdown files hold the tables. Stored intermediate results carry a header
with the digests of their inputs; a later step refuses results produced from
other inputs. Only load `.pkl` files produced by this package.

The figures are drawn from these outputs:

* **Figure 3**, the whole recording of testing subject S008: the true class of
  every window (`windows`) and the predicted classes of `xgboost` (XGBoost) and
  `combination` (XGBoost + multi-scale features + HMM) (`predictions`) in
  `stage3/predictions/S008.pkl`. The spurious transitions marked in red are
  those counted in `schemes.<scheme>.by_subject.S008.spurious.spurious_transitions`
  of `stage3/report/final_report.json`; the script checks the drawn counts
  against it.
* **Figure 4**, confusion matrices of `xgboost` and `combination` on the testing
  subjects and on HAR70+, in row percentages: for each scheme, the sum over
  subjects of `schemes.<scheme>.by_subject.<subject>.confusion` (rows: true
  class, columns: predicted class, both in the class order walking, running,
  standing, sitting, lying, cycling) in `stage3/report/final_report.json` and
  `stage4/report/external_report.json`.

## Results

With the GPU models and software versions used for the paper, the commands above
reproduce bit for bit every number reported for the base classifier selection,
stages 1 to 4 and the sensitivity analysis (Tables 3 to 7, Figures 3 and 4).

## Reproducibility checks

* **Zero look-ahead.** For a set of output times *t* of every held-out subject
  (at random, at every state-chain start and physical segment start, after
  short histories and next to windows excluded from scoring), the recording is
  cut at *t*, everything is recomputed, and all outputs up to *t* must be
  bit-identical to those from the full recording (stages 1 to 4 and the
  sensitivity analysis).
* **Code consistency.** All random processes use fixed seeds. On the same GPU
  model and software versions the results are reproduced exactly; XGBoost and
  the deep classifiers can differ slightly on other GPUs, drivers or CUDA
  versions, and logistic regression (lbfgs) in its last digits on another CPU
  model.

## Code archive

Releases of this repository are archived on Zenodo; `CITATION.cff` gives the
citation of this version.

## Tests

```bash
ruff format --check . && ruff check .
pytest              # unit tests (seconds)
pytest -m slow      # end-to-end runs on synthetic data (CPU, about 10 minutes)
rimmes synthetic --output-dir /tmp/rimmes-synthetic --quick --workers 4   # stage 2 on synthetic data
```

## Citation and license

See `CITATION.cff`. Code: MIT (`LICENSE`). The datasets are distributed by
their authors under their own terms.
