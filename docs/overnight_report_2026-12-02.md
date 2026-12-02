# Overnight report: Stage B, guided sampling, seed replicates (2026-12-02)

All runs used the adopted design from [the architecture findings](lacan_architecture_findings.md)
(FiLM time embedding + v-prediction; 2,048 wide, dropout 0.3, AdamW weight decay 0.01, 10,000
steps, standard scaling), trained on the local RTX 3070. Data: [`results/overnight_2026-12-02/`](../results/overnight_2026-12-02/)
(`summary.csv`, `seed_replicates.csv`, one folder per run).

## In short

1. **Demographic conditioning beats tissue-only conditioning** with the same architecture:
   Fréchet distance 12.6–21.6 vs 28.7, much smaller gaps for Black patients and patients under 40,
   and synthetic-trained classifiers closer to real data for cancer type, race and age.
2. **The best synthetic data comes from the demographics model *without* CFG dropout**
   (`demographics_no_cfg_B`): Fréchet 12.6 (floor 3.0), 1.9% copy share, and a race classifier
   trained on its samples is as good as one trained on real data (0.591 vs 0.568).
3. **Guidance above 1 makes samples less realistic, and not evenly.** Fréchet rises steadily with
   the guidance weight (21.6 → 97.7 at w = 3). Race-only guidance improves fidelity for White
   patients but worsens it for Black, Asian and race-unknown patients. For synthetic data use
   w = 1; treat guidance as an analysis tool, and interpret guided gene differences with care.
4. **Finding 6 holds across seeds.** FiLM + v: Fréchet 20.2 ± 1.5, copy share 1.2% ± 0.2 over
   3 seeds. scalar + x0: Fréchet 16.3 ± 0.7 but a consistent 16.5% ± 0.3 copy share.
5. **Nothing failed.** All 15 trainings/samplings and 15 evaluations completed (00:02–01:47).
   One incident: the keep-awake helper crashed at start (details below); no effect on the runs.

## What ran

| Step | Runs | Time | Status |
|---|---|---|---|
| Stage B training + evaluation | `baseline_B`, `demographics_no_cfg_B`, `cfg_B`, `tissue_cfg_B` | 00:02–00:43 | all OK |
| Guided sampling + evaluation (no retraining) | `cfg_B` at w = 1.5 / 2 / 3 and race = 2; `tissue_cfg_B` at w = 1.5 / 2 / 3 | 00:43–01:09 | all OK |
| Seed replicates + evaluation | FiLM + v and scalar + x0, seeds 2 and 3 | 01:09–01:47 | all OK |

Every run was evaluated with `evaluate_samples.py` (spread, memorisation, Fréchet overall and by
group), `reverse_validation.py` (train-on-synthetic / test-on-real, 5 seeds) and, for trained runs,
`diagnose_model.py`. Checkpoints and samples: `genaiproject_runs/overnight/` (local) and gquinn's
Drive (`genaiproject_backups_standard/<run>`). `cfg_B` is the same configuration and seed as
`cfg_F_film_v` and reproduced its results exactly.

**Incident.** The PowerShell keep-awake helper failed immediately (a type error passing the flag
to `SetThreadExecutionState`), so nothing actively prevented sleep. The PC stayed awake on its own
power settings and the queue finished. If we queue long runs again, that helper needs fixing
first. No other problems; no fixes were needed.

## 1. Stage B: four models, same design

Reference "train on real": cancer-type accuracy 0.926, sex 0.776, race balanced accuracy 0.568,
age MAE 9.15. Real-vs-real Fréchet floor 3.0.

| | Baseline (tissue) | Demographics, no CFG | CFG (demographics) | Tissue CFG |
|---|---|---|---|---|
| Sample spread (real = 1.0) | 1.06 | 0.98 | 1.03 | 1.14 |
| Copy share (no copying ≈ 5%) | 1.5% | 1.9% | 1.0% | 1.1% |
| **Fréchet vs new patients** | 28.7 | **12.6** | 21.6 | 57.4 |
| Precision / recall | 0.99 / 0.72 | 0.99 / 0.68 | 0.98 / 0.68 | 0.97 / 0.67 |
| Density / coverage | 1.36 / 0.98 | 1.85 / 0.99 | 1.46 / 0.98 | 1.09 / 0.93 |
| Correlation score | 0.982 | 0.987 | 0.989 | 0.983 |
| Train-on-synthetic: cancer type | 0.695 | **0.915** | **0.915** | 0.702 |
| sex | 0.721 | **0.773** | 0.750 | 0.721 |
| race (balanced) | 0.462 | **0.591** | 0.555 | 0.410 |
| age MAE (years) | 10.23 | 9.96 | **9.42** | 10.13 |

Fréchet by group (10-component PCA, vs new real patients of that group):

| Group | Baseline (tissue) | Demographics, no CFG | CFG | Tissue CFG |
|---|---|---|---|---|
| all | 17.6 | **6.3** | 12.0 | 34.1 |
| female / male | 22.9 / 14.8 | **8.9 / 6.1** | 14.7 / 11.5 | 40.0 / 31.5 |
| White | 21.2 | **6.9** | 13.3 | 38.0 |
| Black | 35.9 | **15.8** | 19.3 | 54.4 |
| Asian | 24.3 | 21.0 | **12.4** | 40.1 |
| race unknown | 19.7 | **12.7** | 25.2 | 32.3 |
| age < 40 | 68.1 | 32.0 | **27.9** | 72.5 |
| age 40–59 / 60–74 / 75+ | 21.9 / 20.3 / 20.9 | **8.5 / 9.2 / 9.5** | 15.3 / 15.7 / 17.1 | 38.7 / 33.8 / 47.1 |

What this shows:

* **Demographics help**: both demographics models are closer to real data than the tissue-only
  baseline overall and for every group except race-unknown (CFG). The largest gains are for
  patients under 40 (68 → 28–32) and Black patients (36 → 16–19).
* **CFG dropout costs some overall fidelity** (12.6 → 21.6): the CFG model sees each covariate only
  ~77% of the time in training. It is better for Asian patients and under-40s, and best for age.
* **Tissue CFG is worse than the plain baseline** (57.4 vs 28.7). Its config also passed the
  one-hot label directly (`use_y_emb: False`) where the baseline uses the embedding, so label
  dropout and label encoding were confounded. **Resolved in a follow-up run the next morning**
  (`tissue_cfg_B2`, same label encoding, design and seed as the baseline; only label dropout
  differs): Fréchet 60.3 vs 28.7 for the baseline, White / Black / Asian / under-40 39.4 / 53.3 /
  41.0 / 80.5 vs 21.2 / 35.9 / 24.3 / 68.1, coverage 0.94 vs 0.98. So the encoding was not the
  cause: **training with 10% label dropout roughly doubles the distance to real data at w = 1**,
  the same direction as for the demographics models (12.6 without CFG → 21.6 with). Guidance makes
  it worse, as for the CFG model: 63.1 (w = 1.5), 87.1 (2), 123.0 (3). Two bugs had to be fixed
  first: the tissue-CFG label dropout and its guidance wrapper both turned the integer one-hot
  labels into floats, which only breaks with the embedding encoding (commits `4c249ae`, `cce9192`;
  the overnight `tissue_cfg_B` was unaffected). Data: `results/overnight_2026-12-02/tissue_cfg_B2/`.

Caveats: the demographics models condition on cancer type (33 classes) and the tissue models on
tissue (24), so part of the cancer-type accuracy gap (0.915 vs ~0.70) is label resolution
(e.g. three kidney and two lung cancers share a tissue). One seed per Stage B model.

## 2. Guided sampling (same trained models, no retraining)

CFG model (`cfg_B`). w = 1 is plain conditional sampling.

| | w = 1 | joint w = 1.5 | joint w = 2 | joint w = 3 | race-only w = 2 |
|---|---|---|---|---|---|
| Spread | 1.03 | 1.11 | 1.16 | 1.24 | 1.05 |
| Fréchet vs new | **21.6** | 40.8 | 61.1 | 97.7 | 25.1 |
| Precision / recall | 0.98 / 0.68 | 0.98 / 0.69 | 0.97 / 0.70 | 0.94 / 0.73 | 0.98 / 0.70 |
| Coverage | 0.98 | 0.95 | 0.90 | 0.77 | 0.98 |
| Copy share | 1.0% | 0.9% | 0.7% | 0.3% | 1.1% |
| Train-on-synthetic: cancer / race / age | 0.915 / 0.555 / 9.42 | 0.908 / 0.562 / 9.60 | 0.903 / 0.563 / 9.84 | 0.896 / 0.531 / 9.82 | 0.911 / 0.564 / 9.65 |
| Race recall: White / Black / Asian | 0.46 / 0.59 / 0.61 | 0.58 / 0.55 / 0.55 | 0.70 / 0.48 / 0.51 | 0.77 / 0.42 / 0.40 | 0.71 / 0.47 / 0.52 |
| Fréchet: White / Black / Asian / unknown | 13.3 / 19.3 / 12.4 / 25.2 | 23.3 / 36.3 / 31.8 / 42.3 | 34.4 / 51.0 / 47.3 / 58.0 | 54.4 / 81.4 / 73.2 / 85.6 | **11.7** / 39.8 / 31.8 / 46.4 |

Tissue CFG model (`tissue_cfg_B`): Fréchet 57.4 (w = 1) → 60.3 (1.5) → 79.1 (2) → 104.0 (3),
coverage 0.93 → 0.77, train-on-synthetic cancer accuracy 0.70 → 0.66.

What this shows:

* **Guidance trades realism for exaggeration, as CFG is known to**: every metric of distance to
  real data worsens monotonically with w, while copying drops further.
* **It is not even across groups.** With race-only guidance the White group gets slightly *more*
  realistic (13.3 → 11.7) while Black (19.3 → 39.8), Asian (12.4 → 31.8) and race-unknown
  (25.2 → 46.4) get much less so, and a race classifier trained on the guided samples recognises
  White patients more and Black/Asian patients less. One plausible reading: the race direction
  the model learned is dominated by the majority group (72% of training patients).
* **For the gene-discovery analysis** this means guided samples should not be read as realistic
  "patients of race X"; the guided-minus-unguided difference may reflect majority-group structure.
  Any genes it flags need checking against real-data differential expression within the group.

## 3. Seed replicates (Finding 6 error bars)

Three seeds each (1234 from `results/lacan_architecture`, 2 and 3 overnight), mean ± std:

| | FiLM + v (adopted) | scalar + x0 |
|---|---|---|
| Spread | 1.029 ± 0.006 | 1.001 ± 0.006 |
| Copy share | **1.2% ± 0.2** | 16.5% ± 0.3 |
| Fréchet vs new | 20.2 ± 1.5 | **16.3 ± 0.7** |
| Precision / recall | 0.985 / **0.676** | 0.995 / 0.429 |
| Density | 1.49 ± 0.03 | 3.96 ± 0.05 |
| Fréchet White / Black / Asian | 12.1 ± 1.7 / 23.9 ± 4.3 / 15.2 ± 2.5 | 8.1 ± 0.6 / 18.0 ± 3.2 / 11.7 ± 1.3 |
| Train-on-synthetic cancer / race / age | 0.910 / 0.541 / **9.51** | 0.917 / 0.567 / 11.44 |

The trade-off from Finding 6 is stable: scalar + x0 is consistently a little closer to real data
on average but copies training patients ~14× more often and covers far less of the data's
variety; FiLM + v is the safer generator. Per-group Fréchet for Black patients varies most
across seeds (± 3–4), so single-run group differences of that size are not meaningful.

## Suggested next steps (for you to decide)

1. **Which model generates the project's synthetic data?** `demographics_no_cfg_B` has the best
   fidelity; `cfg_B` (w = 1) is close and also supports guidance. They could both be reported.
2. ~~Fix the tissue-CFG comparison~~: done (`tissue_cfg_B2`, see Section 1).
3. ~~Gene discovery~~: done, see [gene_discovery_2026-12-02.md](gene_discovery_2026-12-02.md).
   That doc also covers:
   * a CFG model retrained with tumour subtype as a label (`cfg_B_subtype`, Fréchet 13.3)
   * a literature check
   * a check on two independent (non-TCGA) cohorts, where the breast cancer Black vs White
     signature **does not replicate**

   For everything since the check-in in one place, see
   [post_checkin_results_summary.md](post_checkin_results_summary.md).
4. Seed replicates for the Stage B models (one seed each so far).
5. Fix the keep-awake helper before the next overnight queue.
