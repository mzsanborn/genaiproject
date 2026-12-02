import sys; sys.path.insert(0, ".")
import numpy as np, pandas as pd
from scipy import stats
import external_validation as ev
D = sys.argv[1]
expr, meta = ev.read_series_matrix(f"{D}/GSE37751.txt.gz")
print("value range", float(expr.min().min()), float(expr.max().max()))
g = ev.probe_to_gene(expr, f"{D}/GPL6244.annot.gz")
m = meta[(meta["tissue type"] == "Tumor")]
m = m[m["estrogen receptor status"].isin(["Positive", "Negative"])]
black = (m["race"] == "African-American").values
print("tumours AA", black.sum(), "EA", (~black).sum(), "ER+ share AA/EA", (m["estrogen receptor status"][black]=="Positive").mean().round(2), (m["estrogen receptor status"][~black]=="Positive").mean().round(2))
R = "results/gene_discovery"
e = pd.read_csv(f"{R}/external_GSE78958/genes.csv", dtype={"entrez": str})
gg = g.loc[g.index.intersection(e.entrez), m.index]
r = ev.race_effects(gg, black, m["estrogen receptor status"].values).set_index("entrez")
e = e.set_index("entrez").join(r.add_prefix("bulk_"), how="inner")
print("genes", len(e), "bulk DE q<.05: unadj", (e.bulk_ext_q < .05).sum(), "ER-adj", (e.bulk_ext_adj_q < .05).sum())
for c in ["tcga_real_sd", "tcga_real_adj_subtype_sd", "cfg_B_sd", "cfg_B_subtype_sd", "ext_effect_sd"]:
    print(f"{c:26s} vs bulk unadj {stats.spearmanr(e[c], e.bulk_ext_effect_sd).statistic:+.3f}  ER-adj {stats.spearmanr(e[c], e.bulk_ext_adj_effect_sd).statistic:+.3f}")
rb = e[e.robust]
print("robust same direction in bulk:", round((np.sign(rb.tcga_real_sd) == np.sign(rb.bulk_ext_effect_sd)).mean(), 2))
e.reset_index()[["entrez","symbol","bulk_ext_effect_sd","bulk_ext_q","bulk_ext_adj_effect_sd","bulk_ext_adj_q"]].rename(columns=lambda c: c.replace("bulk_ext", "GSE37751")).to_csv(f"{R}/external_GSE78958/GSE37751_genes.csv", index=False)
