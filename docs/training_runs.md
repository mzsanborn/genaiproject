# Training runs: what differs between them

All runs use the same data: TCGA primary tumours, one sample per patient, 80/10/10 patient-level
split (7,844 / 981 / 981), 978 landmark genes. They also share the same diffusion setup: DDIM,
1,000-step quadratic schedule, EMA 0.999, OneCycle learning rate, batch 2,048.

Each row lists only what changes from the run it builds on. Fréchet is the distance to held-out real
patients in 50-component PCA (real vs real = 3.0); copy share is samples closer to a training
patient than 95% of new real patients (no copying ≈ 5%). Full configs:
`results/<folder>/<run>/config.yml`.

## Conditioning schemes

| Name | Labels the model sees | Label dropout during training |
|---|---|---|
| tissue | tissue type (24), one-hot (embedded or raw) | none |
| tissue CFG | tissue type | 10% of rows lose the label |
| demographics | cancer type (33), sex, race (6 incl. unknown), age (continuous) | none |
| CFG | same as demographics | each label hidden 15% of the time, all labels hidden 10% |
| CFG + subtype | demographics + tumour subtype (92 incl. unknown) | same as CFG |

## 1. Original Lacan et al. architecture (Nov 20–30)

Base settings for all runs in this section:
* 2 blocks, 4,096 wide, dropout 0.1
* Adam, no weight decay, 60,000 steps
* noise level fed as a single scalar, network predicts noise

| Run | Change from base | Fréchet | Copy share | Notes |
|---|---|---|---|---|
| `baseline_maxabs` | tissue labels, max-abs scaling | 54.6 | 59% | Lacan et al. replication as published; memorises |
| `baseline_maxabs_valtracked` | same, sampled from best-validation checkpoint (step 12k) | 1,205 | – | samples far too spread out |
| `cfg_maxabs` | CFG labels, max-abs, best-validation checkpoint (step 16k) | 6,646 | – | |
| `baseline_standard` | tissue labels, **standard (z-score) scaling** | 20.7 | 11.7% | replication baseline we report |
| `cfg_standard` | CFG labels, standard scaling | 55.8 | 17.2% | the "fishy" CFG model |
| `demographics_no_cfg` | demographics labels, standard scaling | 20.9 | 6.2% | mzsanborn |

## 2. Regularisation attempts (Stage A, Dec 1)

Base settings: `cfg_standard` with AdamW and 10,000 steps.

| Run | Width / dropout / weight decay | Fréchet | Copy share |
|---|---|---|---|
| `cfg_A1` | 1,024 / 0.3 / 0.01 | 2,564 | 0% |
| `cfg_A2` | 2,048 / 0.3 / 0.01 | 564 | 0% |
| `cfg_A3` | 1,024 / 0.5 / 0.05 | 3,637 | 0% |

## 3. Architecture fixes (Dec 1)

Base settings: `cfg_A2`. Only the noise-level input and the prediction target change. Seed 1234.

| Run | Noise-level input | Predicts | Fréchet | Copy share |
|---|---|---|---|---|
| `cfg_F_film_eps` | FiLM embedding | noise | 44.6 | 0% |
| `cfg_F_scalar_x0` | scalar | clean profile | 15.5 | 16.8% |
| `cfg_F_scalar_v` | scalar | v | 136.5 | 0% |
| `cfg_F_film_x0` | FiLM | clean profile | 39.5 | 9.3% |
| **`cfg_F_film_v`** | FiLM | v | 21.6 | 1.0% |

`cfg_F_film_v` is the **adopted design**: 2,048 wide, dropout 0.3, AdamW weight decay 0.01, 10,000
steps, FiLM + v, standard scaling. Every run below uses it.

## 4. Seed replicates (Dec 2)

These runs are identical to their parent apart from the random seed (2 or 3).

| Run | Same as | Fréchet | Copy share |
|---|---|---|---|
| `cfg_F_film_v_s2`, `_s3` | `cfg_F_film_v` | 20.6, 18.5 | 1.3%, 1.4% |
| `cfg_F_scalar_x0_s2`, `_s3` | `cfg_F_scalar_x0` | 16.7, 16.6 | 16.5%, 16.2% |

## 5. Main models on the adopted design (Stage B, Dec 2)

All runs here use the same design and seed; only the conditioning changes.

| Run | Conditioning | Other difference | Fréchet | Copy share |
|---|---|---|---|---|
| `baseline_B` | tissue (embedded) | – | 28.7 | 1.5% |
| `demographics_no_cfg_B` | demographics | – | **12.6** | 1.9% |
| `cfg_B` | CFG | identical to `cfg_F_film_v` (reproduced exactly) | 21.6 | 1.0% |
| `tissue_cfg_B` | tissue CFG | labels fed raw one-hot, not embedded | 57.4 | 1.1% |
| `tissue_cfg_B2` | tissue CFG | embedded labels, like `baseline_B`; **the clean comparison** | 60.3 | – |
| `cfg_B_subtype` | CFG + subtype | – | 13.3 | 1.6% |

**What the comparisons isolate:**

| Comparison | Effect it isolates |
|---|---|
| `baseline_B` vs `demographics_no_cfg_B` | demographic vs tissue labels |
| `demographics_no_cfg_B` vs `cfg_B` | CFG label dropout |
| `baseline_B` vs `tissue_cfg_B2` | CFG label dropout, with tissue labels |
| `cfg_B` vs `cfg_B_subtype` | adding subtype |

**Not separate training runs:** guided sampling (w = 1.5 / 2 / 3, race-only w = 2) reuses the trained
`cfg_B` and `tissue_cfg_B` models and only changes sampling. Results are in
`results/overnight_2026-12-02/summary.csv`.

## Where they are

* **Metrics:**
  * sections 1–3: `results/lacan_architecture/` (registry: `runs.csv`)
  * sections 4–5: `results/overnight_2026-12-02/`
  * `cfg_B_subtype` gene analysis: `results/gene_discovery/`
* **Final models:** project Drive, `genaiproject_backups_standard/<run>/model_final.pth`.
