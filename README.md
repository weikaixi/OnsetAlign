# OnsetAlign

Research code for *OnsetAlign forecasts sleep apnea and hypopnea from EEG and oximetry with shared alarm allocation across patients*.

Each bed produces a risk estimate every 10 seconds. An alarm at time t forecasts at least one apnea or hypopnea onset in [t + 30, t + 60) seconds. A controller shares alarm credit across simultaneously replayed nights. Event sensitivity and the fraction of patients with a correct warning measure different outcomes. The pooled false alarm rate is an observed result. Individual patients can exceed one false alarm per hour.

## Run the synthetic checks

Use Python 3.11 or 3.12 in a fresh environment from the repository root.

~~~sh
python -m pip install -r requirements.txt
python -m unittest -v
~~~

The tests cover target boundaries, all three signal grids and agreement of sequential and batched alarm allocation for all eight models. They require no study data or pretrained weights.

## Prepare training records

Obtain the [2018 PhysioNet Challenge](https://physionet.org/content/challenge-2018/), [Dublin](https://physionet.org/content/ucddb/) and [PSG-IPA](https://doi.org/10.13026/esx0-nw71) recordings from the data providers under their terms. Load the channels and respiratory annotations with a reader suitable for the source files. Align them to the recording start. All time arguments below are in seconds.

~~~python
from signals import night
from targets import targets

t, x, baseline = night(left, right, spo2, fs=200, oxygen_fs=200)
y, eligible_events = targets(t, starts, ends, stages)
_, masked, _ = night(None, right, spo2, fs=200, oxygen_fs=200)
~~~

Use central EEG in microvolts for the source (C3–M2 and C4–M1) and saturation in percent. Use the recorded digital EEG channels at 128 Hz with 8 Hz oximetry for Dublin and the right input alone at 256 Hz with 4 Hz oximetry for The Hague. The first decision is at 60 seconds. Each row includes 107 temporal inputs or 41 comparator inputs. Pass one sleep stage per decision or omit stages if unavailable. The first column of y is the binary forecast target. Annotations are for training and evaluation only.

## Fit and score

1. Split by patient before fitting. The paper used 646 source patients for training, 149 for validation and 199 for internal testing. Its development split included a designated 200-patient subset in training. Patient identifiers and split assignments are excluded from this repository.
2. Call `training.fit(records, masked_records)` with two lists of (x, y) and (masked, y) pairs from the training nights. Use a clean working copy for each independent fit. Existing neural checkpoints in `weights/` are reused. This step writes the networks, correction models and training distance reference.
3. Fit the seven alternatives with `comparators.fit_predict(model, train_x, y_train, test_x)` on the stacked 41-column inputs and one-dimensional binary training target. Use concat, eeg or spo for XGBoost with both signals, EEG or oximetry. The other keys are lr, rf, lgbm and catboost.
4. For a new fit, calculate per-night distance with `onsetalign.rolling_distance(reference, x)`. Use the JSON training reference. Calibrate each model with `calibration.fit(scores, labels, lengths, distance)` using validation patients only. The two score rows contain the original and masked validation montages in identical night order. The remaining arrays contain concatenated binary labels, per-night row counts and concatenated distances. Replace the corresponding entry in settings.py before running new evaluations. The published settings are for the study fits.
5. For the CLI, save each x as a NumPy matrix. Start all nights in a replay group together. Use a fresh output filename. Add `--single` for a group with the left lead missing.

~~~sh
python onsetalign.py alarms.csv night1.npy night2.npy
~~~

The output fields are bed, decision time, score, training distance, local reference and alarm. Use `controller.SharedController.tick` for sequential decisions. Each tick consumes only active bed IDs, risks and local references. Start a new controller for each replay group.

## Evaluate and ablate

Use `replay.streams(model, scores, lengths, distance)` for concatenated nights, then `replay.allocate` for zero-based alarm indices. Supply a list of binary label arrays and eligible event counts to `replay.metrics` after allocation. It returns sensitivity, patient coverage and false alarms per patient-hour. The two larger test sets use paired patient resampling. The Hague uses all 32 paired exchanges and reader medians. Apply Holm adjustment within each family of seven comparisons.

Set shared=False in allocate to separate the budgets. In streams, omit one of distance, peak, plateau, fall, entry or surcharge to remove an allocation component. For correction ablations, call `training.fit_correction` and `training.corrected_by_seed` with the same omission key (oxygen, auxiliary, groups or cycle). Compare each seed with its full fit. Use network in corrected_by_seed for the uncorrected mean.

To regenerate figures from the companion analysis tables, place their CSV files under `plots/data/` and run figures.py, clinical.py, ablfig.py, utilityfig.py and workflow.py from the plots directory. Outputs go to `plots/paper/figures/`.

The release contains source code only. It excludes recordings, derived study tables, checkpoints and manuscripts. Recreating the exact study outputs requires the original split, fitted models, resampling draws and input tables. This is a retrospective research implementation.
