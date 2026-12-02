# Post-check-in results summary (2026-12-01 to 2026-12-02)

What changed since the check-in, in one place. Details, full tables and file lists are in the three
source write-ups:
[architecture findings](lacan_architecture_findings.md),
[overnight report](overnight_report_2026-12-02.md),
[gene discovery](gene_discovery_2026-12-02.md).
All work is on branch `cfg-demographics`.

**Metrics used throughout:**
* **Fréchet:** distance to held-out real patients in 50-component PCA. Real vs real = 3.0, lower is
  better.
* **Copy share:** share of samples closer to a training patient than 95% of new real patients are.
  About 5% means no copying.
* **Train-on-synthetic:** a classifier trained on generated samples and tested on real patients.
  The same classifier trained on real data scores cancer type 0.926, sex 0.776, race (balanced)
  0.568, age error 9.15 years.

## Bottom line

1. **The original Lacan et al. denoiser was the problem behind the suspicious CFG results.** It only
   produces good samples once it has overfit. We kept it unchanged as the replication baseline and
   moved all other models to a fixed design (FiLM time embedding + v-prediction).
2. **Conditioning on demographics clearly beats tissue-only conditioning.** The largest gains are
   for Black patients and patients under 40.
3. **Best synthetic data:**
   * `demographics_no_cfg_B` (Fréchet 12.6).
   * `cfg_B_subtype`, CFG with tumour subtype as an extra label (13.3).
   * Plain `cfg_B` (21.6) is usable.
   * Guidance weights above 1 make every model worse, and minority groups worst.
4. **The models reproduce real race differences in expression within cancer types, about as
   faithfully as the training data itself (×1.0–1.4).** They add no discovery power.
5. **The strongest race result, breast cancer Black vs White, does not replicate outside TCGA.**
   The model results are a statement about fidelity to TCGA, not about biology.

## 1. What was wrong with the original architecture

* **It overfits from step 2,000 of 60,000.** Validation loss then doubles.
* **Only the overfit final checkpoint samples well.** Regularised or best-validation checkpoints
  produce samples 2–4× too spread out, with Fréchet 564–3,637.
* **Two design causes:**
  * The noise level enters as one scalar, t/1000, layer-normalised together with the 978 genes.
  * The network predicts noise, so high-noise errors are amplified about 37× into the generated
    profile.

  Diagnostics show the error is locked in during the first ~30% of sampling, and a sampling-side
  cap only partly helps.
* **The original CFG model:** spread 0.68, copy share 17.2%, Fréchet 55.8 (baseline 20.7), and the
  worst results for Black and Asian patients.

## 2. The fix

* **FiLM:** a sinusoidal noise-level embedding that modulates each block.
* **v-prediction:** a different training target that does not amplify high-noise errors.
* **Regularised setup:** 2,048 wide, dropout 0.3, AdamW weight decay 0.01, 10,000 steps, per-gene
  z-scored data.

Three seeds:

| | FiLM + v (adopted) | scalar + x0 (runner-up) |
|---|---|---|
| Fréchet | 20.2 ± 1.5 | 16.3 ± 0.7 |
| Copy share | **1.2% ± 0.2** | 16.5% ± 0.3 |
| Recall | **0.68** | 0.43 |

The runner-up scalar + x0 is slightly closer to real data on average but copies training patients
14× more often, so we took FiLM + v.

## 3. Models with the adopted design

| | Baseline (tissue) | Demographics, no CFG | CFG | CFG + subtype | Tissue CFG |
|---|---|---|---|---|---|
| Run | `baseline_B` | `demographics_no_cfg_B` | `cfg_B` | `cfg_B_subtype` | `tissue_cfg_B2` |
| Fréchet | 28.7 | **12.6** | 21.6 | 13.3 | 60.3 |
| Copy share | 1.5% | 1.9% | 1.0% | 1.6% | – |
| Train-on-synthetic: cancer | 0.695 | **0.915** | **0.915** | 0.906 | – |
| Train-on-synthetic: race (balanced) | 0.462 | **0.591** | 0.555 | – | – |
| Train-on-synthetic: age error (yr) | 10.23 | 9.96 | **9.42** | – | – |

Fréchet by group (10-component PCA):

| Group | Baseline (tissue) | Demographics, no CFG | CFG |
|---|---|---|---|
| White / Black / Asian | 21.2 / 35.9 / 24.3 | 6.9 / 15.8 / 21.0 | 13.3 / 19.3 / 12.4 |
| Age < 40 | 68.1 | 32.0 | 27.9 |

* **Demographic conditioning helps every group.** The biggest gains are Black (36 → 16–19) and
  under-40 (68 → 28–32).
* **CFG training costs overall fidelity** (12.6 → 21.6), because each label is randomly hidden
  during training. Adding subtype as a label recovers it (13.3).
* **Tissue CFG is the clean control.** It matches the baseline exactly except for label dropout,
  and that alone roughly doubles Fréchet (28.7 → 60.3). Two bugs in the tissue-CFG code were fixed
  to make this comparison.
* Caveats:
  * One seed per model.
  * Group Fréchet for Black patients varies by ±3–4 across seeds.
  * Some of the tissue models' lower cancer accuracy is because they distinguish only 24 tissues,
    not 33 cancer types.

## 4. Guidance

* **Raising the guidance weight w degrades fidelity steadily:** Fréchet 21.6 (w = 1), 40.8 (1.5),
  61.1 (2), 97.7 (3).
* **Race-only guidance (w = 2) is uneven:** White 13.3 → 11.7 (better), Black 19.3 → 39.8, Asian
  12.4 → 31.8 (much worse). The learned race direction appears dominated by the majority group (72%
  of training patients).
* **Use w = 1 for synthetic data.** Guided samples are not realistic patients of a given race.

## 5. Race-associated genes

**Design:** 17 comparisons of cancer type × race vs White, including negative controls with no real
differences. Each real patient is generated as both races with everything else fixed, and the
model's per-gene differences are compared with real data.

| Check | Result |
|---|---|
| Model vs real training data | Spearman 0.5–0.97 across 978 genes. Effects enlarged ×1.0–1.4. |
| Model vs real held-out patients | Equal to the real-data ceiling, e.g. BRCA Black 0.91 vs 0.91. Controls about 0. |
| Negative controls | Model reproduces the training data's chance differences too (0.6–0.8), so it cannot separate signal from noise |
| Model "significance" | Meaningless: 150–700 genes flagged even where real data has none |
| Race-only guidance | Same agreement, more flagged genes |

**Adjusting real data for subtype and collection site.** Real race-associated genes by adjustment:

| | None | Subtype | Subtype + site |
|---|---|---|---|
| BRCA Black | 665 | 648 | 401 |
| LIHC Asian | 245 | 234 | 141 |
| KIRC Black | 234 | 198 | 16 |
| UCEC Black | 78 | 67 | 1 |
| BRCA Asian | 129 | 10 | 0 |

Race and site are strongly collinear in TCGA, so the last column is a conservative lower bound.

**Subtype-conditioned model (`cfg_B_subtype`).**
* Its BRCA Black race effect matches the subtype-adjusted real effect (Spearman 0.97, vs 0.89 for
  `cfg_B`). It separates race from subtype as intended.
* UCEC and LIHC improve similarly; KIRC does not.

**Literature check (BRCA Black).**
* Only 6 of 83 published race genes are among the 978 landmark genes. CRYBB2, PSPHL and the SCCS
  signature are not.
* The 5 proliferation genes reported by Stewart et al. 2013 (AURKB, CDC25B, PLK1, CCNB2, CDK1) all
  agree in direction. But that paper used TCGA, and the effects roughly halve after subtype
  adjustment.
* MUC1, from an independent subtype-adjusted cohort, does not hold after adjustment.

**Independent cohorts (BRCA Black).** Spearman of race effects with TCGA:

| | GSE78958 (96 vs 304, microdissected) | GSE37751 (30 vs 31, bulk) |
|---|---|---|
| TCGA real | 0.12 | 0.25 |
| `cfg_B` | 0.06 | 0.20 |
| TCGA subtype-adjusted, `cfg_B_subtype` | about 0 | about 0 |
| Expected if the effect were the same | **0.92** | **0.82** |

* **The pipeline is valid:** basal-like vs luminal A differences agree at 0.91 across datasets.
* **The 228 TCGA-"robust" genes are at chance direction agreement** externally (51–59%).
* **Our held-out check could not catch this,** because held-out TCGA patients share sites and
  batches with the training patients.
* **Candidate causes,** which these data cannot separate:
  * TCGA site or batch effects
  * whole-tissue vs tumour-cell profiling
  * real differences between cohorts

## 6. What we can claim in the report

* **Can:**
  * The fixed architecture generates realistic, non-memorised profiles.
  * Demographic conditioning improves fidelity, most for under-represented groups.
  * Synthetic-trained classifiers come within 1–3 points of real-data accuracy.
  * The models reproduce their training data's race differences within cancer types, up to the
    limit set by that data. With subtype as a label they reproduce the subtype-adjusted
    differences.
* **Cannot:**
  * That the models discover race-associated genes.
  * That any TCGA race signature here is biological. BRCA Black fails external replication, and
    the others don't survive site adjustment or are underpowered.
* **Limitations to state:**
  * Landmark genes only (978).
  * Small minority groups: American Indian/Alaska Native and Native Hawaiian/Pacific Islander
    can't be evaluated.
  * Self-reported race.
  * One seed per main model.
  * CFG guidance above w = 1 harms minority groups most.

## 7. Open items

1. Seed replicates for the main models.
2. Bootstrap confidence intervals for per-group Fréchet.
3. Optional: Huo et al. 2017 subtype-adjusted gene list (needs the eTables), for a larger TCGA
   literature comparison.
4. Fix the keep-awake helper before any further overnight queue.

## Where things are

* **Project Drive, `genaiproject_backups_standard/<run>`:** all 20 runs. Each folder has
  `model_final.pth` (final averaged EMA weights, no training checkpoints), samples, configs,
  metrics and analysis.
* **Repo:**
  * `results/lacan_architecture/`: Sections 1–2
  * `results/overnight_2026-12-02/`: Sections 3–4
  * `results/gene_discovery/`: Section 5
* **Scripts:** `evaluate_samples.py`, `reverse_validation.py`, `diagnose_model.py`,
  `gene_discovery.py`, `external_validation.py`.
