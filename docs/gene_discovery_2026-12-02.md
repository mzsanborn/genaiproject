# Race-associated landmark genes: what the models learned vs real data (2026-12-02)

Models: `cfg_B` (CFG model, plain conditional sampling), `demographics_no_cfg_B`, and `cfg_B` with
race-only guidance w = 2 (all FiLM + v, see the [overnight report](overnight_report_2026-12-02.md)).
Script: [`gene_discovery.py`](../gene_discovery.py). Data: [`results/gene_discovery/`](../results/gene_discovery/).

## In short

1. **The models' race effects are the race differences in their training data, slightly
   enlarged (1.0–1.4×).** Agreement between model effects and real training-patient effects is high
   for every comparison (Spearman 0.5–0.97 across the 978 genes), including negative controls with
   no real race differences.
2. **On held-out patients the model is exactly as good as the real training data, no better.**
   Where a real race difference replicates in held-out patients, the model's does too, to the same
   degree; where it does not (negative controls), neither does the model's.
3. **So the models do not add discovery power: they cannot separate real effects from chance
   differences between small training groups.** Their per-gene "significance" is not meaningful
   (paired samples with shared noise make any non-zero difference significant: 150–700 genes are
   "flagged" even where real data has none).
4. **Breast cancer, Black vs White patients, is the one well-powered, replicable result:**
   228 landmark genes differ in the same direction in real training data, held-out patients and
   both models. **Only partly explained by tumour subtype and collection site:** after adjusting
   for PAM50 subtype and tissue source site, 194 of the 228 remain significant, with effects about
   40% smaller ([subtype and site check](#subtype-and-site-check-brca-black-vs-white)).
5. **Race-only guidance (w = 2) changes nothing substantive**: same agreement with real data,
   more "flagged" genes.

## Design

For each comparison (cancer type C, race R vs White), every real patient of cancer C with race R
or White was generated 4 times as race R and 4 times as White, with the same cancer type, sex, age
and initial noise (deterministic DDIM, 100 steps). The per-gene difference in log2 expression is the
model's race effect; dividing by the real pooled SD gives an effect size comparable with the real
data (Welch t-test on log2(expression + 1); UCEC adjusted for histology). 978 landmark genes.

| Group | Comparisons |
|---|---|
| Main | BRCA Black (held-out validation), KIRC Black, UCEC Black (histology-adjusted), LIHC Asian, BRCA Asian (82% of Asian patients from sites with almost no White patients) |
| Weak real signal | COAD Black, LUAD Black |
| Negative controls (≤ 6 real differences) | KIRP, HNSC, CESC, LUSC, THCA Black; STAD, THCA, UCEC Asian |
| Confounded, not interpreted | ESCA Asian (45/46 squamous vs 37% of White; 83% one site), BLCA Asian (50% from mostly-Asian sites) |

## The key check: training data vs held-out patients

Spearman correlation across the 978 genes, `cfg_B` (`demographics_no_cfg_B` gives the same
pattern, within about ±0.2; full table in `generalisation_check.csv`):

| Comparison | Real DE genes (FDR < 0.05) | Model vs real **training** patients | Model vs real **held-out** patients | Real training vs real held-out (ceiling) |
|---|---|---|---|---|
| BRCA Black | 665 | 0.97 | **0.91** | 0.91 |
| UCEC Black | 78 | 0.86 | **0.57** | 0.56 |
| LIHC Asian | 245 | 0.92 | **0.57** | 0.59 |
| KIRC Black | 234 | 0.89 | **0.27** | 0.37 |
| BRCA Asian | 129 | 0.88 | **0.30** | 0.36 |
| COAD / LUAD Black | 24 / 13 | 0.74 / 0.80 | **0.20 / 0.36** | 0.29 / 0.34 |
| KIRP / CESC Black (controls) | 3 / 0 | 0.71 / 0.82 | **−0.07 / −0.22** | 0.02 / −0.11 |
| LUSC / THCA Black (controls) | 0 / 0 | 0.71 / 0.62 | **0.19 / 0.17** | 0.11 / 0.14 |
| STAD / THCA Asian (controls) | 3 / 0 | 0.76 / 0.63 | **0.33 / 0.10** | 0.21 / 0.23 |
| ESCA / BLCA Asian (confounded) | 435 / 441 | 0.93 / 0.94 | 0.75 / 0.85 | 0.75 / 0.85 |

(Held-out groups other than BRCA Black are small: 4–34 patients, so their correlations are noisy.)

The model column tracks the ceiling column almost exactly. A model that had learned only real
biology would agree less with the training data in the controls and could exceed the ceiling;
a model inventing effects would agree poorly with both. Neither happens.

## Breast cancer, Black vs White: robust genes

182 Black and 755 White patients (held-out: 43 vs 142, 230 real DE genes on their own).
228 genes are "robust": significant in real data (all patients and held-out alone), same direction
in held-out, and same direction in both models (`BRCA_black_robust_genes.csv`). Top 15 by real
effect size (SD units; positive = higher in Black patients):

| Gene | Real | Held-out | `cfg_B` | `demographics_no_cfg_B` |
|---|---|---|---|---|
| ARHGEF12 | −1.02 | −0.89 | −1.75 | −1.87 |
| BAX | +1.00 | +0.93 | +1.86 | +1.65 |
| EFCAB14 | −0.97 | −0.90 | −1.42 | −1.34 |
| NFKBIB | +0.94 | +0.80 | +1.50 | +1.40 |
| SCAND1 | +0.89 | +0.96 | +1.57 | +1.38 |
| MRPL12 | +0.88 | +0.68 | +1.53 | +1.34 |
| STK25 | +0.87 | +0.90 | +1.11 | +1.11 |
| PSRC1 | +0.87 | +0.74 | +1.31 | +1.18 |
| AURKB | +0.87 | +0.61 | +1.31 | +1.20 |
| MIF | +0.85 | +0.84 | +1.60 | +1.52 |
| PLEKHJ1 | +0.85 | +0.72 | +1.48 | +1.34 |
| PUF60 | +0.84 | +0.65 | +1.20 | +1.19 |
| EXOSC4 | +0.84 | +0.68 | +1.35 | +1.24 |
| NUP85 | +0.83 | +0.65 | +0.99 | +0.89 |
| SLC25A46 | −0.83 | −0.77 | −1.30 | −1.29 |

## Subtype and site check: BRCA Black vs White

PAM50 subtypes from the TCGA Pan-Cancer Atlas subtype table (`TCGASubtype.20170308.tsv.gz`, UCSC Xena
Pan-Cancer hub; saved in `newdata/external_subtypes/`), available for all 937 patients. Subtype mix
differs strongly by race (Basal-like 35% of Black vs 15% of White patients; Luminal A 34% vs 58%),
so it was the first suspect. Race coefficient per gene from OLS on log2 expression:

| Adjusted for | Black / White | Real DE genes | Robust 228 still significant | Median effect (SD) |
|---|---|---|---|---|
| nothing | 182 / 755 | 680 | 228 | 0.59 |
| PAM50 subtype | 182 / 755 | 648 | 226 | 0.51 |
| tissue source site | 182 / 755 | 599 | 217 | 0.44 |
| subtype + site | 182 / 755 | 401 | 194 | 0.34 |
| subtype + site, sites with both Black and White patients only | 164 / 563 | 393 | 191 | 0.33 |

Within each subtype the race difference persists (Luminal A 489 DE genes, Luminal B 126,
Basal-like 303, HER2-enriched 182, Normal-like 59; pattern correlation with the unadjusted
difference 0.72–0.85).

So subtype composition and collection site together explain about 40% of the effect size, but most
of the race-associated differences remain. Not adjusted for: tumour purity, stage, and genetic
ancestry itself; "race" here still means race plus anything correlated with it. The models learned
the unadjusted mixture (Spearman 0.97 with unadjusted vs 0.87–0.88 with subtype + site-adjusted real
effects); separating race from subtype inside a model would need subtype as an extra conditioning
label and retraining. Files: `BRCA_black_adjustments.csv`, `BRCA_black_subtype_adjusted.csv`,
`BRCA_black_within_subtype.csv`, `BRCA_pam50_by_race.csv`.

## Race-only guidance (w = 2)

Spearman with real effects is unchanged (e.g. BRCA Black 0.96 vs 0.97, held-out 0.90 vs 0.91),
while the number of "flagged" genes rises (e.g. 727 → 848 for BRCA Black, 387 → 637 for THCA
Black, a control). Guidance exaggerates the learned difference; it does not make it more correct.

## What this means for the project

* Synthetic data from these models preserves real race differences within cancer types, including
  where they generalise (BRCA Black) — a useful property for "train on synthetic" uses.
* But the models are **not** a discovery tool for new race-associated genes: everything they show
  is already in the real training data, with the same noise. Gene-level claims should come from
  real-data statistics; the models can at most reproduce them.
* An honest framing for the report: "the covariate-conditioned models faithfully reproduce
  race-associated expression differences present in the training data, to the extent those
  differences replicate in held-out patients, and amplify them modestly."

## Files

| File | Contents |
|---|---|
| `<model>/<CANCER>_<race>.csv` | per gene: model effect (SD, log2FC, q), real effect (SD, log2FC, q, DE flag); BRCA Black also held-out effect and q |
| `<model>/summary.csv` | per comparison: n, real DE count, model flagged, overlap, precision/recall, Spearman, top-50 hit rate |
| `generalisation_check.csv` | model vs training-real vs held-out-real correlations, amplification, both models |
| `BRCA_black_robust_genes.csv` | the 228 robust genes |
