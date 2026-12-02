# Why we moved away from the Lacan et al. (2026) denoiser architecture

*Findings from 2026-11-20 to 2026-12-01. All numbers come from the files in
[`results/lacan_architecture/`](../results/lacan_architecture/); see [Data and reproduction](#data-and-reproduction).*

## Summary

We replicated the DDIM denoiser of Lacan et al. (2026) as our baseline and built the covariate
(CFG) model on the same network. With our corrected data (patient-level split, per-gene standard
scaling), that architecture has four problems:

1. **It overfits almost immediately.** Validation noise-prediction loss is lowest at step 2,000 of
   60,000 and then more than doubles (308 → 659 for the baseline). There is no point in training at
   which it both generalises and generates good samples.
2. **It only generates realistic samples in its late, overfit state.** Checkpoints with the best
   validation loss, and regularised versions trained to avoid overfitting, generate samples 2–8×
   too spread out (Fréchet distance 549–6,646 vs 20.7 for the final checkpoint).
3. **We traced this to two design choices.** The noise level enters as a single scalar t/1000,
   layer-normalised together with the 978 gene values, and the network predicts noise, whose errors
   are amplified ~37× into the generated profile at high noise. Diagnostics show the regularised
   models are worse than predicting the mean profile at high noise, and that the excess spread is
   locked in during the first ~30% of the sampling trajectory.
4. **Samples remain far from real data and least faithful for minority groups.** Even the best
   final checkpoints are ~7× the real-vs-real Fréchet floor overall, and about 2–10× worse for Black and
   Asian patients than for White patients.

We therefore keep the original architecture **unchanged as the replication baseline**, and added
the standard remedies from the diffusion literature as options: a sinusoidal noise-level embedding
applied by FiLM, and clean-profile (x0) or v-prediction. **Tested on the regularised setup
([Finding 6](#finding-6-fixing-the-time-input-and-the-prediction-target)), FiLM + v-prediction
fixes all four problems at once:** samples with the right spread (1.03), essentially no
memorisation (1.0% vs 11.7–17.2% for the original architecture under standard scaling), a
Fréchet distance comparable to the original's best (21.6 vs 20.7), much more even quality across
groups (Asian 12.4, White 13.3 vs 38.2 and 4.0), and classifiers trained on its samples come
within 1–3 points of real-data accuracy for cancer type, sex and race, and within 0.3 years for
age. This is the design we adopt for the remaining runs.

## Background: the replicated architecture

From `src/generation/ddim/models/diffusion_ddim.py` and the tuned hyperparameters in
`src/generation/ddim/results/tissue_search_tcga_landmark.csv` (Lacan et al.'s search):

| Component | Lacan et al. setting |
|---|---|
| Network | 2 residual MLP blocks, 4,096 wide (~63M parameters), dropout 0.1, LayerNorm |
| Noise-level input | `t/1000` as **one extra input** concatenated to the 978 genes, layer-normalised together with them (`is_time_embed: False`; the sinusoidal option also ends in a 1-dimensional output, `dim_t: 1`) |
| Conditioning | tissue type, one-hot, concatenated into each block |
| Target | noise (eps-prediction), simple MSE loss |
| Schedule | 1,000 steps, quadratic β from 1e-4 to 0.02 (√ᾱ at t = 999 is 0.027) |
| Training | Adam, lr 1.4e-3 (OneCycle), no weight decay, batch 2,048, 15,000 epochs = **60,000 steps**, EMA 0.999 |
| Data scaling | max-abs per gene (`maxabs`) |

Before any architecture question we fixed the data pipeline, which changes what the model sees:
the original split was by sample (260 patients appeared in both train and test), normal and
metastatic samples were included, and the loader had train and test swapped. We now use primary
tumours only, one sample per patient, and an 80/10/10 patient-level split (7,844 / 981 / 981). The
original hyperparameter search ran on the leaky split, which rewards memorisation.

## Finding 1: with max-abs scaling the model memorises its training patients

Runs `baseline_maxabs`, `baseline_maxabs_valtracked`, `cfg_maxabs`.

Under max-abs scaling the real data's spread is tiny (std 0.089) compared with the diffusion noise
(std 1.0).

* **Generalisation gap.** Final checkpoint: noise-prediction loss 8.49 on training patients vs
  32.70 (validation) and 33.04 (test). The step-14,000 checkpoint was better on new patients
  (27.18 val) than the final one ([recorded values](../results/lacan_architecture/recorded_2026-11-20_maxabs_losses.csv)).
* **Memorisation.** 59.0% of generated samples are closer to a training patient than 95% of real
  held-out patients are (no copying ≈ 5%).
* **Metrics look excellent because of this.** Precision 1.000, density 12.4 (≈ 1 is normal), but
  recall only 0.437. Precision cannot distinguish realistic samples from near-copies.
* **Only the end-of-training checkpoint samples well.** Checkpoints with the best validation loss
  (step 12k–16k) generate samples with std 0.58–0.67 vs 0.089 for real data, and Fréchet distances
  of 1,205 and 6,646 ([spreads](../results/lacan_architecture/recorded_2026-11-20_maxabs_midtraining_sample_spread.csv)).

## Finding 2: with standard scaling it overfits from step 2,000

Runs `baseline_standard`, `cfg_standard`, `demographics_no_cfg` (same architecture, per-gene z-scores).

| Validation loss at step | 2,000 | 10,000 | 30,000 | 60,000 |
|---|---|---|---|---|
| `baseline_standard` | **308.1** (best) | 463.9 | 582.8 | 658.6 |
| `cfg_standard` | **304.7** (best) | 458.5 | 569.2 | 639.0 |

The final checkpoints do generate reasonable samples, with less memorisation than under max-abs:

| Final checkpoint | Spread (real = 1.0) | Copy share | Fréchet vs new (floor 3.0) | Correlation | Precision / recall |
|---|---|---|---|---|---|
| `baseline_standard` | 0.80 | 11.7% | 20.7 | 0.978 | 0.976 / 0.413 |
| `demographics_no_cfg` | 0.80 | 6.2% | 20.9 | 0.980 | 0.974 / 0.490 |
| `cfg_standard` | 0.68 | 17.2% | 55.8 | 0.970 | 0.989 / 0.283 |

The samples are too narrow (spread 0.68–0.80) and still ~7× the real-vs-real floor. Group-level
gaps persist (Fréchet in a 10-component PCA space, generated vs new real patients of that group):

| Group | `baseline_maxabs` | `baseline_standard` | `demographics_no_cfg` | `cfg_standard` |
|---|---|---|---|---|
| all | 26.4 | 4.5 | 5.6 | 21.7 |
| White | 23.9 | 4.0 | 4.8 | 19.8 |
| Black | 46.0 | 21.5 | 18.6 | 35.3 |
| Asian | 81.2 | 38.2 | 40.5 | 67.4 |
| age < 40 | 38.1 | 35.0 | 25.3 | 43.0 |
| age 75+ | 41.8 | 9.2 | 11.4 | 22.2 |

(Small groups have upward-biased Fréchet distances; American Indian/Alaska Native and Native
Hawaiian/Pacific Islander have too few held-out patients to evaluate.)

Note on loss values: training loss under standard scaling plateaus around 90 vs about 9 under
max-abs. This is expected and not a defect: with max-abs data the noisy input is almost pure
noise, so predicting the noise is easy. Loss values are only comparable within one scaling.

## Finding 3: regularising it removes the overfitting but breaks sampling

Stage A (`cfg_A1`–`cfg_A3`): smaller networks, more dropout, AdamW weight decay, 10,000 steps.

| | `cfg_A1` | `cfg_A2` | `cfg_A3` |
|---|---|---|---|
| Width / dropout / weight decay | 1,024 / 0.3 / 0.01 | 2,048 / 0.3 / 0.01 | 1,024 / 0.5 / 0.05 |
| Best validation loss (step) | **293.9** (10k) | 297.8 (5k) | 303.4 (10k) |
| Loss: train subset / validation | 264.6 / 291.1 | 198.7 / 297.8 | 284.4 / 300.9 |
| **Sample spread** (real = 1.0) | **3.19** | **1.97** | **4.03** |
| Precision / recall | 0.000 / 0.998 | 0.007 / 0.990 | 0.000 / 1.000 |
| Fréchet vs new (floor 3.0) | 2,564 | 564 | 3,637 |
| Copy share | 0% | 0% | 0% |
| Cancer-type accuracy, train real / train synthetic | 0.92 / 0.36 | 0.92 / 0.65 | 0.92 / 0.19 |

The best validation loss of any run (A1, 293.9), with no memorisation, gives the worst samples.
The more strongly regularised, the more over-dispersed. The original architecture's good samples
depend on the long, overfit training regime.

## Finding 4: the cause is in the high-noise steps

`diagnose_model.py` on `cfg_A1` and `cfg_A2` ([A1](../results/lacan_architecture/cfg_A1/diagnostics.csv),
[A2](../results/lacan_architecture/cfg_A2/diagnostics.csv)):

* **Error by noise level.** The error of the implied clean profile on validation patients at
  t = 700 / 800 / 900 / 999 is 0.74 / 1.77 / 6.64 / 39.6 (A1) and 0.64 / 1.42 / 5.01 / 28.8 (A2).
  Above ≈ 1 is worse than predicting the average profile; a well-trained model stays at or below
  it. At t = 999 a noise-prediction error is multiplied by 1/√ᾱ ≈ 37 in the clean profile.
* **Where along the trajectory.** In a 100-step DDIM run of A1, the spread of the predicted clean
  profile is 5.8 at the first step and 3.0 by step 30, and stays there. The low-noise steps refine
  detail around the wrong spread; they do not correct it.
* **Not the sampler.** More DDIM steps make it slightly worse (A1: 2.9 at 50 steps → 3.4 at
  1,000); stochastic sampling (η = 1) only partly helps (A2: 2.0 → 1.4).

Why the architecture struggles here: predicting noise from almost-pure noise needs the output to
depend precisely on the noise level, but the network receives it as one layer-normalised scalar
among 979 inputs, so the same noise level reaches the first layer as a different number for
different samples. The overfit models compensate by memorising the training data.

## Finding 5: a sampling-side patch helps but is not a fix

Limiting the predicted clean profile during sampling (`x0_std_cap`, `x0_clip` in
`generalized_steps`) without retraining ([table](../results/lacan_architecture/sampling_limits.csv)):

| `cfg_A2`, 100 DDIM steps | Spread | Fréchet vs new | Correlation | Precision / recall |
|---|---|---|---|---|
| unchanged | 1.99 | 597 | 0.78 | 0.02 / 0.99 |
| per-sample std capped at 1.2 (best) | 1.00 | 84 | 0.79 | 0.22 / 0.77 |
| clip ±3 + stochastic sampling | 0.71 | 144 | 0.74 | 0.99 / 0.24 |

Capping fixes the spread and cuts the Fréchet distance 6–24×, but the correlation score stays at
0.75–0.79 (vs ~0.98 for the final original checkpoints): gene–gene structure is still wrong.

## Finding 6: fixing the time input and the prediction target

Five CFG runs on the `cfg_A2` setup (2,048 wide, dropout 0.3, AdamW weight decay 0.01,
10,000 steps, standard scaling), changing only the noise-level input (scalar or FiLM) and the
prediction target (noise, clean profile x0, or v). Trained on a local RTX 3070, one run per
configuration. The original architecture's final checkpoints (60,000 steps) are shown for
reference.

| | Original arch. `baseline_standard` | Original arch. `cfg_standard` | `cfg_A2` scalar + noise | FiLM + noise | scalar + x0 | scalar + v | FiLM + x0 | **FiLM + v** |
|---|---|---|---|---|---|---|---|---|
| Sample spread (real = 1.0) | 0.80 | 0.68 | 1.97 | 1.18 | 0.995 | 1.24 | 1.12 | **1.03** |
| Copy share (no copying ≈ 5%) | 11.7% | 17.2% | 0% | 0% | 16.8% | 0% | 9.3% | **1.0%** |
| Fréchet vs new (floor 3.0) | 20.7 | 55.8 | 564 | 44.6 | **15.5** | 136.5 | 39.5 | 21.6 |
| Precision / recall | 0.98 / 0.41 | 0.99 / 0.28 | 0.01 / 0.99 | 0.35 / 0.85 | 0.995 / 0.43 | 0.92 / 0.76 | 0.95 / 0.78 | **0.98 / 0.68** |
| Density (≈ 1 is normal) / coverage | 8.0 / 1.00 | 11.3 / 1.00 | 0.00 / 0.01 | 0.38 / 0.57 | 4.0 / 1.00 | 0.56 / 0.72 | 1.31 / 0.92 | **1.46 / 0.98** |
| Correlation score | 0.978 | 0.970 | 0.880 | 0.960 | 0.989 | 0.967 | 0.991 | 0.989 |
| Clean-profile error at t = 900 / 999 (val) | – | – | 5.0 / 28.8 | 6.6 / 38.0 | 0.61 / 0.65 | 0.64 / 0.67 | 0.63 / 0.67 | 0.63 / 0.68 |
| Best validation loss at step | 2,000 of 60k | 2,000 of 60k | 5,000 | 4,000 | 10,000 | 8,000 | 10,000 | 8,000 |

Fréchet distance by group (10-component PCA, generated vs new real patients of the group):

| Group | Original `baseline_standard` | Original `cfg_standard` | scalar + x0 | FiLM + x0 | **FiLM + v** |
|---|---|---|---|---|---|
| all | 4.5 | 21.7 | 6.8 | 19.7 | 12.0 |
| White | 4.0 | 19.8 | 8.3 | 20.8 | 13.3 |
| Black | 21.5 | 35.3 | 15.6 | 31.8 | 19.3 |
| Asian | 38.2 | 67.4 | 11.3 | 19.7 | 12.4 |
| race unknown | 17.8 | 30.1 | 14.0 | 31.7 | 25.2 |
| age < 40 | 35.0 | 43.0 | 25.9 | 36.2 | 27.9 |
| age 75+ | 9.2 | 22.2 | 13.3 | 25.8 | 17.1 |

Reverse validation (classifier trained on samples, tested on real test patients; 5 seeds; trained
on real data: cancer-type accuracy 0.926, sex 0.776, race balanced accuracy 0.568, age MAE 9.15):

| | `cfg_A2` | FiLM + noise | scalar + x0 | scalar + v | FiLM + x0 | **FiLM + v** |
|---|---|---|---|---|---|---|
| Cancer type | 0.648 | 0.541 | 0.917 | 0.903 | 0.900 | **0.915** |
| Sex | 0.726 | 0.660 | 0.769 | 0.762 | 0.745 | 0.750 |
| Race (balanced) | 0.362 | 0.358 | 0.554 | 0.560 | 0.506 | 0.555 |
| Age MAE (years) | 10.18 | 10.80 | 11.21 | 9.60 | 9.50 | **9.42** |

What this shows:

* **Changing the prediction target fixes the high-noise steps.** With x0 or v prediction the
  clean-profile error at high noise is 0.6–0.7 (below 1, i.e. better than predicting the mean),
  versus 5–38 with noise prediction, and the sample spread no longer depends on the number of
  sampling steps (x0 run: 1.00 at 50 steps, 1.05 at 1,000).
* **FiLM alone also helps** (Fréchet 564 → 44.6) but does not fix the high-noise error.
* **The combination FiLM + v is the best balance:** right spread, essentially no memorisation,
  balanced precision and recall, coverage 0.98, the most even quality across racial groups, and
  synthetic-trained classifiers within 1–3 points of real-data accuracy (0.3 years for age).
* **scalar + x0** has the lowest overall Fréchet distance (15.5) but memorises (16.8%) and covers
  less of the real data's variety (recall 0.43, density 4.0).
* Validation losses are not comparable across prediction targets (each model is measured in its
  own objective). With x0 and v prediction the best validation loss is at or near the end of
  training, so the overfitting of Findings 1–2 does not appear within 10,000 steps.

Seed replicates (added 2026-12-02, three seeds each): FiLM + v has Fréchet 20.2 ± 1.5 and copy
share 1.2% ± 0.2; scalar + x0 has Fréchet 16.3 ± 0.7 and copy share 16.5% ± 0.3. The trade-off is
stable across seeds ([overnight report](overnight_report_2026-12-02.md#3-seed-replicates-finding-6-error-bars)).

Caveats: 10,000 steps only, and the per-group comparison with `baseline_standard` mixes
architecture and conditioning (tissue-only vs demographics). Stage B (all four models with the
adopted design) separates these; see the [overnight report](overnight_report_2026-12-02.md).

## Decision

* **Baseline:** the original Lacan et al. architecture and settings stay available unchanged
  (all new options default to off; existing checkpoints load unchanged), so the replication can
  be reported as is.
* **Adopted design for the remaining runs:** FiLM time embedding + v-prediction, on the
  regularised setup (2,048 wide, dropout 0.3, AdamW weight decay 0.01, 10,000 steps):
  `model.time_embed=film model.prediction=v` (`src/generation/ddim/models/diffusion_ddim.py`).
  * `model.time_embed=film`: 128-dim sinusoidal noise-level embedding → MLP → per-block FiLM
    scale/shift (Ho et al., 2020; Perez et al., 2018; Dhariwal & Nichol, 2021).
  * `model.prediction=v`: the network predicts v = √ᾱ·ε − √(1−ᾱ)·x0 (Salimans & Ho, 2022), so
    high-noise errors are not amplified. (`x0` is also available.)
* Validation loss is tracked during training for every run but **is not used to pick the sampling
  checkpoint** (`sampling.use_best: False`), because lower validation loss did not mean better
  samples (Findings 1 and 3).

## Open items

1. ~~Stage B, guided sampling, seed replicates~~: done 2026-12-02, see the
   [overnight report](overnight_report_2026-12-02.md).
2. Seed replicates for the Stage B models.
3. Confidence intervals for the per-group Fréchet distances (bootstrap) and equal-size subgroups.

## Data and reproduction

[`results/lacan_architecture/`](../results/lacan_architecture/):

| File | Contents |
|---|---|
| `runs.csv` | every run: date, scaling, model, width, dropout, optimiser, weight decay, steps, time input, prediction target |
| `<run>/config.yml` | full training config |
| `<run>/val_loss.csv` | validation loss every 1,000 steps (fixed noise, EMA weights) |
| `<run>/train_loss_every10epochs.csv` | training loss, every 10th epoch |
| `<run>/sample_metrics_5runs.csv` | precision, recall, density, coverage, AATS, correlation, Fréchet (5 sampling runs) |
| `<run>/evaluation.csv` | spread, memorisation, Fréchet overall and by group, losses (`evaluate_samples.py`) |
| `<run>/reverse_validation.csv` | train-on-synthetic / train-on-real classifiers, 5 seeds (`reverse_validation.py`) |
| `cfg_A1/`, `cfg_A2/`, `cfg_F_*/` `diagnostics.csv` | error by noise level, sampler sweep, trajectory (`diagnose_model.py`) |
| `cfg_F_*/` | Finding 6 runs (trained locally; checkpoints in gquinn's Drive, `genaiproject_backups_standard/cfg_F_*`) |
| `sampling_limits.csv`, `sampling_limits_test.py` | Finding 5 |
| `recorded_2026-11-20_*.csv` | values computed on 2026-11-20 from checkpoints deleted since to save Drive space |

Checkpoints for the standard-scaling and Stage A runs are in gquinn's Drive
(`genaiproject_backups_standard`); max-abs runs keep samples, metrics and logs only in the project
Drive (`genaiproject_backups`). Evaluations of the earlier runs were recomputed on 2026-12-01 from
their saved samples with `evaluate_samples.py` (held-out set = validation + test patients); the
max-abs copy share is 59.0% with that reference (55.3% when computed on validation patients only).

## References

* Lacan, A., André, R., Sebag, M., Hanczar, B. (2026). In silico generation of gene expression profiles using diffusion models. *BMC Bioinformatics* 27(1):160.
* Ho, J., Jain, A., Abbeel, P. (2020). Denoising diffusion probabilistic models. *NeurIPS*.
* Song, J., Meng, C., Ermon, S. (2021). Denoising diffusion implicit models. *ICLR*.
* Perez, E., Strub, F., de Vries, H., Dumoulin, V., Courville, A. (2018). FiLM: visual reasoning with a general conditioning layer. *AAAI*.
* Dhariwal, P., Nichol, A. (2021). Diffusion models beat GANs on image synthesis. *NeurIPS*.
* Salimans, T., Ho, J. (2022). Progressive distillation for fast sampling of diffusion models. *ICLR*.
* Kynkäänniemi, T., Karras, T., Laine, S., Lehtinen, J., Aila, T. (2019). Improved precision and recall metric for assessing generative models. *NeurIPS*.
* Naeem, M. F., Oh, S. J., Uh, Y., Choi, Y., Yoo, J. (2020). Reliable fidelity and diversity metrics for generative models. *ICML*.
