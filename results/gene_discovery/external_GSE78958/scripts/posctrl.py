import sys; sys.path.insert(0, ".")
import numpy as np, pandas as pd
from scipy import stats
import external_validation as ev
from src.generation.ddim.covariates import SUBTYPE_OF_SAMPLE
D = sys.argv[1]
expr, meta = ev.read_series_matrix(f"{D}/GSE78958.txt.gz")
g = ev.probe_to_gene(expr, f"{D}/GPL571.annot.gz")
sub = meta["tumor subtype (via breastprs)"]
eth = meta["patient ethnicity"]
t = pd.concat([pd.read_csv(f"newdata/data_RNAseq_RTCGA_L978/{s}_df_covariates.csv") for s in ["train","val","test"]])
t = t[t.cohort == "BRCA"]
st = t.full_barcode.map(SUBTYPE_OF_SAMPLE)
genes = [c for c in t.columns if c.isdigit() and c in g.index]
X = np.log2(np.clip(t[genes].astype(float).values, 0, None) + 1)
def d(a, b): return (a.mean(0) - b.mean(0)) / np.sqrt((a.var(0, ddof=1) + b.var(0, ddof=1)) / 2)
E = g.loc[genes].values.T.astype(float)
print("genes", len(genes))
print("TCGA PAM50 counts", st.value_counts().to_dict())
tc = d(X[(st == "BRCA.Basal").values], X[(st == "BRCA.LumA").values])
ex = d(E[(sub == "Basal Like").values], E[(sub == "Luminal A").values])
print("basal vs lumA, Spearman across genes:", round(stats.spearmanr(tc, ex).statistic, 3))
# race within Luminal A only, both datasets
rt = t.race.values
tl = d(X[((st == "BRCA.LumA") & (rt == "black")).values], X[((st == "BRCA.LumA") & (rt == "white")).values])
el = d(E[((sub == "Luminal A") & (eth == "African American")).values], E[((sub == "Luminal A") & (eth == "European American")).values])
print("race within LumA, Spearman:", round(stats.spearmanr(tl, el).statistic, 3))
print("TCGA race unadjusted (recomputed) vs ext:", round(stats.spearmanr(d(X[rt=='black'], X[rt=='white']), d(E[(eth=='African American').values], E[(eth=='European American').values])).statistic, 3))
