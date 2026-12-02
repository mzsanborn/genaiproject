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
   **But it does not replicate in two independent (non-TCGA) cohorts** (Spearman 0.12 and 0.25,
   against 0.8–0.9 expected), so it is robust within TCGA only
   ([independent cohorts](#independent-cohorts-the-tcga-brca-race-signature-does-not-replicate)).
5. **Race-only guidance (w = 2) changes nothing substantive**: same agreement with real data,
   more "flagged" genes.
6. **A CFG model that also conditions on tumour subtype (`cfg_B_subtype`) separates race from
   subtype**: its BRCA Black effects match subtype-adjusted real effects (Spearman 0.97), and its
   samples are closer to real data (Fréchet 13.3 vs 21.6). After subtype + site adjustment, only
   BRCA Black and LIHC Asian keep substantial real race differences
   ([details](#subtype-conditioned-cfg-model-cfg_b_subtype)).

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

## Subtype-conditioned CFG model (`cfg_B_subtype`)

To separate race from subtype inside the model, `cfg_B` was retrained with tumour subtype as a fifth
conditioning label (Pan-Cancer Atlas `Subtype_Selected`, 92 labels including "unknown"; same design,
seed and CFG dropout as `cfg_B`). The race contrasts then hold each patient's subtype fixed, so the
model effect is a within-subtype race effect. Real-data effects were recomputed three ways: no
adjustment, subtype-adjusted, and subtype + tissue source site (OLS; `gene_discovery.py --adjust`).

Sample quality is better than `cfg_B` (the subtype label is very informative):

| | `cfg_B` | `cfg_B_subtype` |
|---|---|---|
| Fréchet vs new patients (floor 3.0) | 21.6 | **13.3** |
| Copy share | 1.0% | 1.6% |
| Train-on-synthetic cancer type | 0.915 | 0.906 |

Spearman between model and real effects across 978 genes, by real-data adjustment
(none / subtype / subtype + site):

| Comparison | Real DE genes | `cfg_B` | `cfg_B_subtype` |
|---|---|---|---|
| BRCA Black | 665 / 648 / 401 | **0.97** / 0.89 / 0.87 | 0.84 / **0.97** / **0.91** |
| UCEC Black | 78 / 67 / 1 | 0.85 / 0.75 / 0.46 | 0.78 / 0.83 / 0.55 |
| LIHC Asian | 245 / 234 / 141 | 0.91 / 0.88 / 0.62 | 0.87 / 0.89 / 0.67 |
| KIRC Black | 234 / 198 / 16 | 0.84 / 0.73 / 0.53 | 0.81 / 0.67 / 0.60 |
| BRCA Asian | 129 / 10 / 0 | 0.85 / 0.62 / 0.04 | 0.74 / 0.72 / 0.10 |
| COAD / LUAD Black | 24 / 13 → 0 / 0 with site | 0.70 / 0.78 (none) | 0.74 / 0.73 (none) |

What this shows:

* **The subtype model does what it was meant to in breast cancer**: its race effect matches the
  subtype-adjusted real effect (0.97) as closely as `cfg_B` matched the unadjusted one, and it is
  closer than `cfg_B` to the subtype + site-adjusted effect (0.91 vs 0.87). UCEC and LIHC move the
  same way; KIRC does not (0.73 → 0.67 vs subtype-adjusted), where subtype calls are coarse.
* Held-out agreement for BRCA Black against *unadjusted* held-out effects drops (0.91 → 0.85), as
  expected: the model is now estimating a different (within-subtype) quantity.
* **Real race differences mostly do not survive subtype + site adjustment.** Only BRCA Black (401
  DE genes) and LIHC Asian (141) keep a substantial number; KIRC drops to 16, UCEC to 1, BRCA Asian,
  COAD and LUAD to 0. Caveat: in TCGA, race and collection site are strongly collinear (some sites
  contribute almost only one race), so site adjustment can absorb real race effects; the subtype +
  site column is a conservative lower bound, not the truth.
* The conclusion of this report is unchanged: the subtype model reproduces the (now subtype-adjusted)
  real differences, it does not find new ones.

Files: `cfg_B_subtype/`, `cfg_B_subtype__real_adj_subtype/`, `cfg_B_subtype__real_adj_subtype_site/`,
`cfg_B__real_adj_subtype/`, `cfg_B__real_adj_subtype_site/`, `subtype_model_comparison.csv`.

## Literature check: BRCA Black vs White

83 genes reported in four published studies, with the direction stated where the paper gives it
(`literature_genes_BRCA_black.csv`):
* Stewart et al. 2013, PLoS ONE: TCGA, the same patients as ours. Its Table 2, plus the Aurora B /
  PLK1 pathway and p53/BRCA1 subnetwork genes named in its text and Figure 2.
* Parada et al. 2017, Breast Cancer Res: an independent cohort (CBCS), PAM50-adjusted.
* Wang et al. 2020, Carcinogenesis: an independent cohort (SCCS) with a 59-gene signature,
  PAM50-adjusted.
* Martin et al. 2009 and Huo et al. 2017 (CRYBB2).

**Only 6 of the 83 are among our 978 landmark genes.** The well-known race signature genes (CRYBB2,
PSPHL, SQLE, TYMS, GSTT2, RETN, and all of the SCCS signature) are not landmarks, so they cannot be
checked.

| Gene | Literature (Black vs White) | Real | Held-out | `cfg_B` | Real, subtype-adjusted | `cfg_B_subtype` |
|---|---|---|---|---|---|---|
| AURKB | up (Stewart; Aurora B pathway) | +0.87 | +0.61 | +1.31 | +0.48 | +0.72 |
| CDC25B | up (Stewart; subnetwork) | +0.71 | +0.51 | +1.12 | +0.39 | +0.62 |
| PLK1 | up (Stewart; PLK1 pathway) | +0.59 | +0.35 | +0.96 | +0.21 | +0.47 |
| CCNB2 | up (Stewart; subnetwork) | +0.55 | +0.31 | +0.89 | +0.18 | +0.42 |
| CDK1 | up (Stewart; subnetwork) | +0.49 | +0.21 | +0.55 | +0.19 | +0.16 |
| MUC1 | down (Parada, subtype-adjusted) | −0.22 | +0.10 | −0.23 | +0.04 (n.s.) | −0.07 |
| TP53, BRCA1 | not different (Stewart) | +0.08, −0.17 (n.s.) | +0.09, −0.16 | +0.00, −0.11 | | |

Effects are in SD units. AURKB and CDC25B are among the 228 robust genes.

* **Every overlapping gene agrees in direction**, in real data and in both models, including the two
  reported as not different. But the five that agree come from an earlier analysis of TCGA itself,
  so this is consistency with a published analysis of largely the same patients, not independent
  confirmation.
* These five are proliferation genes, and their race difference roughly halves after subtype
  adjustment: much of it is the higher share of basal-like tumours in Black patients. The subtype
  model reproduces this shrinkage.
* The one gene from an independent, subtype-adjusted cohort (MUC1) agrees only before adjustment;
  in TCGA after subtype adjustment, and in held-out patients, the difference is gone.
* So the literature check supports "the model reproduces published TCGA findings", but the landmark
  gene set is too small to test the independent race signatures.

## Independent cohorts: the TCGA BRCA race signature does not replicate

Two public breast-tumour cohorts with self-reported race, from GEO (`external_validation.py`;
results in `external_GSE78958/`):

| | GSE78958 | GSE37751 |
|---|---|---|
| Patients | 96 African American, 304 European American | 30 African American, 31 European American |
| Tissue | laser-microdissected tumour epithelium | bulk tumour |
| Platform | Affymetrix U133A 2.0 (959 of 978 landmarks) | Affymetrix HuGene 1.0 ST (936) |
| Adjustment | PAM50 subtype | ER status (no PAM50 given) |

Spearman across landmark genes between race effects (Black / African American vs White / European
American):

| TCGA source | GSE78958, unadjusted | GSE78958, subtype-adjusted | GSE37751, unadjusted | GSE37751, ER-adjusted |
|---|---|---|---|---|
| TCGA real, unadjusted | 0.12 | 0.07 | 0.25 | 0.24 |
| TCGA real, subtype-adjusted | −0.08 | 0.01 | 0.01 | 0.01 |
| `cfg_B` | 0.06 | 0.04 | 0.20 | 0.20 |
| `cfg_B_subtype` | −0.12 | −0.02 | 0.02 | 0.02 |
| **Expected if the effect were the same** (TCGA subsample of that size vs the rest of TCGA) | **0.92** (0.89–0.94) | | **0.82** (0.67–0.89) | |

Checks that the pipeline works:
* **Basal-like vs luminal A differences agree at 0.91** between GSE78958 and TCGA. Gene mapping,
  platform and processing are therefore not the problem.
* The two GEO cohorts agree with each other only weakly (0.24).

Of the 228 "robust" genes, 51% (GSE78958) and 59% (GSE37751) have the same direction, against 50%
expected by chance. 11 are significant in the same direction in GSE78958.

What this means:
* **The BRCA Black vs White signature is robust within TCGA but does not carry over to other
  cohorts.** Our "held-out" patients come from the same sites, protocols and batches as the training
  patients, so that check could not detect a TCGA-specific signal.
* The only part that transfers to the bulk cohort is the unadjusted effect (0.25), and it disappears
  after subtype adjustment. This is consistent with subtype composition being the main shared
  component.
* Possible explanations, which these data cannot separate:
  * TCGA site and batch effects. This fits the site-adjustment result above.
  * Bulk vs microdissected tissue. Tumour purity and the stromal and immune fraction differ by race
    in some reports, but the bulk cohort does not agree much better.
  * Genuine differences between populations or cohorts. Self-reported race is a coarse proxy for
    ancestry.
* **Consequence for the project:** the models faithfully learn TCGA's race differences, including
  any that are TCGA-specific. A gene-level claim would need replication outside TCGA, which for
  this comparison fails. The defensible claim is about model fidelity to its training data, not
  about biology.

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
