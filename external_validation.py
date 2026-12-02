"""External check of the BRCA Black vs White race effects on an independent cohort (GEO GSE78958).

GSE78958: 424 primary breast tumours (laser-microdissected epithelium), Affymetrix U133A 2.0 (GPL571),
log2 values, self-reported ethnicity and PAM50 subtype (BreastPRS). We compare African American vs
European American patients, per landmark gene, unadjusted and adjusted for PAM50 subtype, and correlate
those effects (across genes) with the TCGA real effects and the models' effects.

usage: python external_validation.py SERIES_MATRIX.txt.gz GPL571.annot.gz
Writes results/gene_discovery/external_GSE78958/{genes.csv,summary.csv}.
"""
import gzip
import os
import sys

import numpy as np
import pandas as pd
from scipy import stats

R = "results/gene_discovery"
OUT = f"{R}/external_GSE78958"


def read_series_matrix(path):
    chars, rows = {}, []
    with gzip.open(path, "rt", encoding="utf8", errors="replace") as f:
        lines = f.read().splitlines()
    samples = None
    for ln in lines:
        if ln.startswith("!Sample_geo_accession"):
            samples = [s.strip('"') for s in ln.split("\t")[1:]]
        elif ln.startswith("!Sample_characteristics_ch1"):
            vals = [s.strip('"') for s in ln.split("\t")[1:]]
            key = vals[0].split(": ")[0]
            chars[key] = [v.split(": ", 1)[1] if ": " in v else None for v in vals]
    start = lines.index("!series_matrix_table_begin") + 1
    end = lines.index("!series_matrix_table_end")
    from io import StringIO
    expr = pd.read_csv(StringIO("\n".join(lines[start:end])), sep="\t", index_col=0)
    meta = pd.DataFrame(chars, index=samples)
    return expr, meta


def probe_to_gene(expr, annot_path):
    with gzip.open(annot_path, "rt", encoding="utf8", errors="replace") as f:
        lines = f.read().splitlines()
    start = next(i for i, ln in enumerate(lines) if ln.startswith("ID\t"))
    end = next((i for i, ln in enumerate(lines) if ln.startswith("!platform_table_end")), len(lines))
    from io import StringIO
    ann = pd.read_csv(StringIO("\n".join(lines[start:end])), sep="\t", dtype=str)[["ID", "Gene ID"]].dropna()
    ann = ann[~ann["Gene ID"].str.contains("///")]          # drop probes mapping to several genes
    ann = ann.set_index("ID")["Gene ID"]
    expr = expr.copy()
    expr.index = expr.index.astype(str)        # some platforms use numeric probe IDs
    e = expr.loc[expr.index.intersection(ann.index)]
    e = e.assign(entrez=ann.loc[e.index].values, mean=e.mean(axis=1))
    # one probe per gene: highest mean expression (standard choice)
    best = e.sort_values("mean", ascending=False).groupby("entrez").head(1)
    return best.drop(columns="mean").set_index("entrez")


def race_effects(g, black, subtype):
    """per gene: unadjusted standardised difference + Welch q; subtype-adjusted OLS coefficient / SD + q."""
    X = np.column_stack([np.ones(len(black)), black.astype(float),
                         pd.get_dummies(subtype, drop_first=True).astype(float).values])
    rows = []
    for gene, y in g.iterrows():
        y = y.values.astype(float)
        a, b = y[black], y[~black]
        sd = np.sqrt(((len(a) - 1) * a.var(ddof=1) + (len(b) - 1) * b.var(ddof=1)) / (len(a) + len(b) - 2))
        p_unadj = stats.ttest_ind(a, b, equal_var=False).pvalue
        beta, *_ = np.linalg.lstsq(X, y, rcond=None)
        resid = y - X @ beta
        dof = len(y) - X.shape[1]
        cov = np.linalg.inv(X.T @ X) * (resid @ resid) / dof
        t = beta[1] / np.sqrt(cov[1, 1])
        rows.append(dict(entrez=gene, ext_effect_sd=(a.mean() - b.mean()) / sd, ext_p=p_unadj,
                         ext_adj_effect_sd=beta[1] / sd, ext_adj_p=2 * stats.t.sf(abs(t), dof)))
    df = pd.DataFrame(rows)
    for c in ["ext_p", "ext_adj_p"]:
        df[c.replace("_p", "_q")] = stats.false_discovery_control(df[c].values)
    return df


def main(series, annot):
    expr, meta = read_series_matrix(series)
    eth = meta["patient ethnicity"]
    keep = eth.isin(["African American", "European American"]).values
    sub = meta["tumor subtype (via breastprs)"][keep]
    g = probe_to_gene(expr, annot)[meta.index[keep]]
    black = (eth[keep] == "African American").values
    print(f"GSE78958: {black.sum()} African American, {(~black).sum()} European American; "
          f"{len(g)} genes on the array")

    tcga = pd.read_csv(f"{R}/cfg_B/BRCA_black.csv", dtype={"entrez": str})
    tcga = tcga.rename(columns={"real_effect_sd": "tcga_real_sd", "real_q": "tcga_real_q",
                                "heldout_effect_sd": "tcga_heldout_sd", "model_effect_sd": "cfg_B_sd"})
    adj = pd.read_csv(f"{R}/cfg_B_subtype__real_adj_subtype/BRCA_black.csv", dtype={"entrez": str})
    tcga["tcga_real_adj_subtype_sd"] = tcga.entrez.map(adj.set_index("entrez").real_effect_sd)
    tcga["cfg_B_subtype_sd"] = tcga.entrez.map(adj.set_index("entrez").model_effect_sd)
    nocfg = pd.read_csv(f"{R}/demographics_no_cfg_B/BRCA_black.csv", dtype={"entrez": str})
    tcga["demographics_no_cfg_B_sd"] = tcga.entrez.map(nocfg.set_index("entrez").model_effect_sd)
    robust = set(pd.read_csv(f"{R}/BRCA_black_robust_genes.csv", dtype={"entrez": str}).entrez)
    tcga["robust"] = tcga.entrez.isin(robust)

    g = g.loc[g.index.intersection(tcga.entrez)]
    print(f"{len(g)} of {len(tcga)} landmark genes on the array")
    ext = race_effects(g, black, sub.values)
    d = tcga.merge(ext, on="entrez")
    os.makedirs(OUT, exist_ok=True)
    cols = ["entrez", "symbol", "robust", "tcga_real_sd", "tcga_real_q", "tcga_heldout_sd", "tcga_real_adj_subtype_sd",
            "cfg_B_sd", "cfg_B_subtype_sd", "demographics_no_cfg_B_sd",
            "ext_effect_sd", "ext_q", "ext_adj_effect_sd", "ext_adj_q"]
    d[cols].to_csv(f"{OUT}/genes.csv", index=False)

    summ = []
    for ext_col, label in [("ext_effect_sd", "unadjusted"), ("ext_adj_effect_sd", "subtype-adjusted")]:
        for src in ["tcga_real_sd", "tcga_real_adj_subtype_sd", "tcga_heldout_sd",
                    "cfg_B_sd", "cfg_B_subtype_sd", "demographics_no_cfg_B_sd"]:
            r = stats.spearmanr(d[src], d[ext_col]).statistic
            summ.append(dict(external=label, compared_with=src, spearman=round(r, 3)))
    s = pd.DataFrame(summ)
    s.to_csv(f"{OUT}/summary.csv", index=False)
    print(s.pivot(index="compared_with", columns="external", values="spearman").to_string())

    sig = d.ext_q < 0.05
    sig_adj = d.ext_adj_q < 0.05
    rb = d[d.robust]
    print(f"\nexternal DE genes (q<0.05): unadjusted {sig.sum()}, subtype-adjusted {sig_adj.sum()}")
    print(f"robust 228 on array: {len(rb)}; same direction externally: "
          f"{(np.sign(rb.tcga_real_sd) == np.sign(rb.ext_effect_sd)).mean():.0%} (unadj), "
          f"{(np.sign(rb.tcga_real_sd) == np.sign(rb.ext_adj_effect_sd)).mean():.0%} (adj); "
          f"same direction AND q<0.05: {((np.sign(rb.tcga_real_sd) == np.sign(rb.ext_effect_sd)) & (rb.ext_q < 0.05)).sum()} (unadj), "
          f"{((np.sign(rb.tcga_real_sd) == np.sign(rb.ext_adj_effect_sd)) & (rb.ext_adj_q < 0.05)).sum()} (adj)")
    tde = d[d.tcga_real_q < 0.05]
    print(f"TCGA DE genes on array: {len(tde)}; same direction externally {(np.sign(tde.tcga_real_sd) == np.sign(tde.ext_effect_sd)).mean():.0%}")
    sub_tab = pd.crosstab(sub.values, np.where(black, "AA", "EA"), normalize="columns").round(2)
    print("\nPAM50 by group:\n", sub_tab.to_string())


if __name__ == "__main__":
    main(*sys.argv[1:3])
