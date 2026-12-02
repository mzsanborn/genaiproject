"""
Race-associated landmark genes within cancer types: what the model learned vs real TCGA data.

For each comparison (cancer type C, race R vs White):
  Model ("counterfactual"): every real patient with cancer C and race R or White is generated
    twice, once with race = R and once with race = White, keeping their cancer type, sex and age
    and the SAME initial noise (deterministic DDIM, eta = 0), k times per patient. The per-gene
    difference (log2 expression, after undoing the model's scaling) is the model's learned race
    effect for that patient; a paired t-test across patients (BH-FDR over 978 genes) gives the
    model's flagged genes.
  Real: Welch t-test of log2(expression + 1) between real R and White patients of cancer C
    (all splits), BH-FDR; optionally adjusted for histology (OLS, race coefficient).
    Effect sizes are mean differences divided by the pooled real SD of the gene (Cohen's d).
  Held-out check (where requested): the real test on held-out (val + test) patients only, plus the
    agreement between training-patient and held-out real effects as a reference ceiling.

Usage (local GPU):
  python gene_discovery.py --run <run dir with logs/tcga/{config.yml,ckpt.pth}> --name cfg_B [--guidance race=2]
Writes results/gene_discovery/<name>/<comparison>.csv (per gene) and summary.csv.
"""
import argparse, gzip, os, sys, time
import numpy as np
import pandas as pd
import torch
import yaml
from scipy import stats
from sklearn.preprocessing import StandardScaler

REPO = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, REPO)
from src.generation.ddim.datasets.utils import load_tcga, LANDMARK_FILE  # noqa: E402
from src.generation.ddim.covariates import encode_covariates, RACES, COLS, SUBTYPE_OF_SAMPLE  # noqa: E402
from src.generation.ddim.runners.diffusion import get_beta_schedule, build_model  # noqa: E402
from src.generation.ddim.models.ema import EMAHelper  # noqa: E402
from src.generation.ddim.models.diffusion_cfg import CFGWrapper  # noqa: E402
from src.generation.ddim.functions.denoising import generalized_steps  # noqa: E402

COMPARISONS = [  # (cancer, race, role, adjust_for_histology, heldout_check)
    ("BRCA", "black", "main", False, True),
    ("KIRC", "black", "main", False, False),
    ("UCEC", "black", "main", True, False),
    ("LIHC", "asian", "main", False, False),
    ("BRCA", "asian", "main (site caveat)", False, False),
    ("COAD", "black", "weak signal", False, False),
    ("LUAD", "black", "weak signal", False, False),
    ("KIRP", "black", "negative control", False, False),
    ("HNSC", "black", "negative control", False, False),
    ("CESC", "black", "negative control", False, False),
    ("LUSC", "black", "negative control", False, False),
    ("THCA", "black", "negative control", False, False),
    ("STAD", "asian", "negative control", False, False),
    ("THCA", "asian", "negative control", False, False),
    ("UCEC", "asian", "negative control", False, False),
    ("ESCA", "asian", "confounded (histology, site)", False, False),
    ("BLCA", "asian", "confounded (site)", False, False),
]
FDR, MIN_D, TOP_K = 0.05, 0.2, 50


def bh(p):
    p = np.nan_to_num(np.asarray(p, float), nan=1.0); n = len(p); o = np.argsort(p)
    q = p[o] * n / np.arange(1, n + 1); q = np.minimum.accumulate(q[::-1])[::-1]
    out = np.empty(n); out[o] = np.minimum(q, 1); return out


def gene_symbols(ids):
    path = os.path.join(REPO, "newdata", "Homo_sapiens.gene_info.gz")
    gi = pd.read_csv(path, sep="\t", dtype=str, usecols=["GeneID", "Symbol"])
    m = dict(zip(gi.GeneID, gi.Symbol))
    return [m.get(i, i) for i in ids]


def welch(a, b):
    t, p = stats.ttest_ind(a, b, axis=0, equal_var=False)
    return np.nan_to_num(p, nan=1.0)


def ols_race_p(Y, is_r, covar):
    """p-value (and coefficient) of race in Y ~ 1 + race + dummies(covariates), per gene.
    covar: one array of labels, or a list of such arrays."""
    covars = covar if isinstance(covar, list) else [covar]
    D = [pd.get_dummies(pd.Series(c).fillna("NA").astype(str), drop_first=True).to_numpy(float) for c in covars]
    X = np.column_stack([np.ones(len(Y)), is_r.astype(float)] + D)
    beta, *_ = np.linalg.lstsq(X, Y, rcond=None)
    resid = Y - X @ beta; dof = len(Y) - np.linalg.matrix_rank(X)
    s2 = (resid ** 2).sum(0) / dof
    cov = np.linalg.pinv(X.T @ X)[1, 1]
    t = beta[1] / np.sqrt(s2 * cov)
    return 2 * stats.t.sf(np.abs(t), dof), beta[1]


def load_model(run, device):
    cfg = yaml.unsafe_load(open(os.path.join(run, "logs", "tcga", "config.yml")))
    st = torch.load(os.path.join(run, "logs", "tcga", "ckpt.pth"), map_location=device, weights_only=False)
    m = build_model(cfg).to(device); m.load_state_dict(st[0])
    if cfg.model.ema:
        e = EMAHelper(cfg.model.ema_rate); e.register(m); e.load_state_dict(st[-1]); e.ema(m)
    m.eval()
    betas = torch.from_numpy(get_beta_schedule(cfg.diffusion.beta_schedule, beta_start=cfg.diffusion.beta_start,
                                               beta_end=cfg.diffusion.beta_end,
                                               num_diffusion_timesteps=cfg.diffusion.num_diffusion_timesteps)).float().to(device)
    return cfg, m, betas, st[3]


@torch.no_grad()
def generate(net, betas, y, noise, steps, device, bs=2048):
    out = []
    for i in range(0, len(y), bs):
        xs, _ = generalized_steps(noise[i:i + bs].to(device), range(0, len(betas), len(betas) // steps), net, betas,
                                  y=y[i:i + bs].to(device), eta=0.0)
        out.append(xs[-1].float().cpu())
    return torch.cat(out).numpy()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True); ap.add_argument("--name", required=True)
    ap.add_argument("--guidance", default="", help="e.g. race=2 (CFG models only); empty = plain conditional")
    ap.add_argument("--k", type=int, default=4, help="generated pairs per patient")
    ap.add_argument("--steps", type=int, default=100)
    ap.add_argument("--only", default="", help="comma-separated subset, e.g. BRCA:black")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--adjust", default="none", choices=["none", "subtype", "subtype+site"],
                    help="adjust the REAL race effect (OLS) for tumour subtype (Pan-Cancer Atlas) and/or "
                         "tissue source site, in addition to histology where the comparison asks for it")
    args = ap.parse_args()
    out_dir = os.path.join(REPO, "results", "gene_discovery", args.name); os.makedirs(out_dir, exist_ok=True)

    cfg, model, betas, step = load_model(args.run, args.device)
    assert getattr(cfg.data, "conditioning", "tissue") == "covariates", "needs a demographics-conditioned model"
    weights = {}
    if args.guidance:
        k_, v_ = args.guidance.split("="); weights = {k_.strip(): float(v_)}
    net = CFGWrapper(model, weights)

    landmarks = pd.read_csv(LANDMARK_FILE, dtype=str)["genes_ids"].tolist()
    symbols = gene_symbols(landmarks)
    splits = {s: load_tcga(split=s) for s in ("train", "val", "test")}
    for s, df in splits.items():
        df["split"] = s
    allp = pd.concat(splits.values(), ignore_index=True)
    scaler = StandardScaler().fit(splits["train"][landmarks].to_numpy(np.float32))  # same as the training loader
    clin = pd.read_csv(os.path.join(REPO, "newdata", "clinical.tsv"), sep="\t", index_col=0)
    clin["patient"] = clin.index.str[:12]
    hist = clin.drop_duplicates("patient").set_index("patient")["histological_type"]
    allp["histology"] = allp.full_barcode.str[:12].map(hist)
    to_log = lambda X: np.log2(np.clip(X, 0, None) + 1)

    only = {tuple(x.split(":")) for x in args.only.split(",") if x}
    summary = []
    print(f"model {args.name}: checkpoint step {step}, guidance {weights or 'none (plain conditional)'}, k={args.k}")
    for cancer, race, role, adj_hist, heldout in COMPARISONS:
        if only and (cancer, race) not in only:
            continue
        t0 = time.time()
        sub = allp[(allp.cohort == cancer) & allp.race.isin([race, "white"])].reset_index(drop=True)
        is_r = (sub.race == race).to_numpy()
        real = to_log(sub[landmarks].to_numpy(np.float64))
        sd = np.sqrt((real[is_r].var(0, ddof=1) + real[~is_r].var(0, ddof=1)) / 2); sd[sd == 0] = np.nan
        # ---- real-data race effect
        real_d = (real[is_r].mean(0) - real[~is_r].mean(0)) / sd
        covs = []
        if adj_hist:
            covs.append(sub.histology.to_numpy())
        if args.adjust in ("subtype", "subtype+site"):
            covs.append(sub.full_barcode.map(SUBTYPE_OF_SAMPLE).fillna("unknown").to_numpy())
        if args.adjust == "subtype+site":
            covs.append(sub.full_barcode.str[5:7].to_numpy())
        if covs:  # adjusted effect = race coefficient (in SD units), adjusted p-value
            p_real, coef = ols_race_p(real, is_r, covs)
            real_d = coef / sd
        else:
            p_real = welch(real[is_r], real[~is_r])
        q_real = bh(p_real)
        # ---- model counterfactual: same patients, race set to R vs White, shared noise
        y = encode_covariates(sub)
        y = y.repeat_interleave(args.k, 0)
        g = torch.Generator().manual_seed(0)
        noise = torch.randn(len(y), 978, generator=g)
        yR, yW = y.clone(), y.clone()
        yR[:, COLS["race"]] = RACES.index(race); yW[:, COLS["race"]] = RACES.index("white")
        xR = to_log(scaler.inverse_transform(generate(net, betas, yR, noise, args.steps, args.device)))
        xW = to_log(scaler.inverse_transform(generate(net, betas, yW, noise, args.steps, args.device)))
        diff = (xR - xW).reshape(len(sub), args.k, -1).mean(1)          # per patient
        model_mean = diff.mean(0); model_d = model_mean / sd
        _, p_model = stats.ttest_1samp(diff, 0.0, axis=0); q_model = bh(p_model)
        flag_model = (q_model < FDR) & (np.abs(model_d) >= MIN_D)
        flag_real = q_real < FDR
        ok = np.isfinite(real_d) & np.isfinite(model_d)
        rho = stats.spearmanr(model_d[ok], real_d[ok]).correlation
        top = np.argsort(-np.abs(np.nan_to_num(model_d)))[:TOP_K]
        both = flag_model & flag_real
        row = dict(comparison=f"{cancer} {race} vs white", role=role, histology_adjusted=adj_hist, real_adjustment=args.adjust,
                   n_race=int(is_r.sum()), n_white=int((~is_r).sum()),
                   real_DE=int(flag_real.sum()), model_flagged=int(flag_model.sum()), overlap=int(both.sum()),
                   precision=both.sum() / max(flag_model.sum(), 1), recall=both.sum() / max(flag_real.sum(), 1),
                   real_DE_base_rate=flag_real.mean(),
                   direction_agreement=float((np.sign(model_d[both]) == np.sign(real_d[both])).mean()) if both.any() else np.nan,
                   spearman_model_vs_real=rho, top50_in_real_DE=float(flag_real[top].mean()),
                   mean_abs_model_d=float(np.nanmean(np.abs(model_d))), mean_abs_real_d=float(np.nanmean(np.abs(real_d))))
        per_gene = pd.DataFrame(dict(entrez=landmarks, symbol=symbols, model_effect_sd=model_d, model_log2fc=model_mean,
                                     model_q=q_model, model_flagged=flag_model, real_effect_sd=real_d,
                                     real_log2fc=real[is_r].mean(0) - real[~is_r].mean(0), real_q=q_real, real_DE=flag_real))
        if heldout:
            ho = (sub.split != "train").to_numpy(); trn = ~ho
            ho_d = (real[ho & is_r].mean(0) - real[ho & ~is_r].mean(0)) / sd
            tr_d = (real[trn & is_r].mean(0) - real[trn & ~is_r].mean(0)) / sd
            q_ho = bh(welch(real[ho & is_r], real[ho & ~is_r]))
            okh = np.isfinite(ho_d) & ok
            row.update(n_heldout=f"{int((ho & is_r).sum())} vs {int((ho & ~is_r).sum())}",
                       heldout_DE=int((q_ho < FDR).sum()),
                       spearman_model_vs_heldout=stats.spearmanr(model_d[okh], ho_d[okh]).correlation,
                       spearman_trainreal_vs_heldout=stats.spearmanr(tr_d[okh], ho_d[okh]).correlation,
                       model_flagged_in_heldout_DE=float((q_ho[flag_model] < FDR).mean()) if flag_model.any() else np.nan,
                       heldout_DE_base_rate=float((q_ho < FDR).mean()))
            per_gene["heldout_effect_sd"] = ho_d; per_gene["heldout_q"] = q_ho
        per_gene.sort_values("model_effect_sd", key=np.abs, ascending=False).to_csv(
            os.path.join(out_dir, f"{cancer}_{race}.csv"), index=False)
        summary.append(row)
        print(f"  {cancer} {race:<5} [{role}] n={row['n_race']}/{row['n_white']}: real DE {row['real_DE']}, model flagged "
              f"{row['model_flagged']}, overlap {row['overlap']}, spearman {rho:.2f}, top50-in-real {row['top50_in_real_DE']:.2f}"
              + (f", held-out spearman {row['spearman_model_vs_heldout']:.2f} (real-train ceiling "
                 f"{row['spearman_trainreal_vs_heldout']:.2f})" if heldout else "") + f"  [{time.time() - t0:.0f}s]")
    pd.DataFrame(summary).to_csv(os.path.join(out_dir, "summary.csv"), index=False)
    print("saved", out_dir)


if __name__ == "__main__":
    main()
