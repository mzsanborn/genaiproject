"""
Evaluate one model's generated samples against real data (run on Colab).

Checks (all in the generator's own scaled space; real data rescaled with the run's scaler):
  spread        std of generated vs real data (a quick sanity check: should be similar)
  memorisation  distance from each generated sample to its nearest real TRAINING patient,
                compared with the same distance for real held-out patients (val + test).
                "copy_share" = share of samples closer to a training patient than 95% of real
                new patients are: ~5% means no copying; much higher means memorisation.
  frechet       PCA-50 (fit on real train): generated vs train, generated vs held-out, and the
                real-vs-real floor (train vs held-out)
  group frechet PCA-10, per sex / race / age group: generated samples of that group vs held-out
                real patients of that group, with the real-vs-real floor. Sample i belongs to
                the group of training patient i (it was generated from i's conditioning).
                Groups with < 30 held-out patients are flagged as unreliable.
  losses        (--losses) noise-prediction loss of the run's checkpoint on train / val / test,
                EMA weights, fixed noise. Downloads the ~1 GB checkpoint.

Usage on Colab:
  python evaluate_samples.py --model cfg --from_backup genaiproject_backups_standard
  python evaluate_samples.py --model cfg --from_backup genaiproject_backups_standard --images images_g2
  python evaluate_samples.py --run /content/runs/cfg --losses
Results are printed, saved as evaluation[_<images>].csv in the run folder, and uploaded next to the
backup when --from_backup is used.
"""
import argparse, os, sys
import numpy as np
import pandas as pd
import torch
import yaml
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

REPO = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, REPO)
from src.generation.ddim.datasets.utils import get_tcga_datasets, load_tcga  # noqa: E402
from src.metrics.frechet import calculate_fid  # noqa: E402
from reverse_validation import check_sample_order  # noqa: E402

AGE_BINS, AGE_LABELS = [0, 39, 59, 74, 200], ["<40", "40-59", "60-74", "75+"]
RACES_EVAL = ["white", "black", "asian", "aian", "nhpi", "unknown"]
MIN_GROUP = 30


def fetch(model, backup_root, dest, images, with_ckpt):
    from src.generation.ddim.remote_backup import make_backend
    be = make_backend("drive", f"{backup_root}/{model}")
    files = ["logs/tcga/config.yml", f"image_samples/{images}/samples.csv",
             f"image_samples/{images}/samples_label.csv"]
    if with_ckpt:
        files.append("logs/tcga/ckpt.pth")
    for rel in files:
        if not be.download(rel, os.path.join(dest, rel)):
            raise FileNotFoundError(f"{rel} not found in My Drive/{backup_root}/{model}")
    print(f"downloaded {len(files)} files from My Drive/{backup_root}/{model}")
    return be


def nn_dist(A, B, device, bs=1024):
    Bt = torch.tensor(B, dtype=torch.float32, device=device)
    out = []
    for i in range(0, len(A), bs):
        a = torch.tensor(A[i:i + bs], dtype=torch.float32, device=device)
        out.append(torch.cdist(a, Bt).min(1).values.cpu())
    return torch.cat(out).numpy()


def diffusion_losses(run, cfg, device, draws):
    from eval_loss import split_loss
    from src.generation.ddim.runners.diffusion import get_beta_schedule, build_model
    from src.generation.ddim.models.ema import EMAHelper
    states = torch.load(os.path.join(run, "logs", "tcga", "ckpt.pth"), map_location=device, weights_only=False)
    model = build_model(cfg).to(device)
    model.load_state_dict(states[0])
    if cfg.model.ema:
        ema = EMAHelper(cfg.model.ema_rate); ema.register(model); ema.load_state_dict(states[-1]); ema.ema(model)
    model.eval()
    betas = torch.from_numpy(get_beta_schedule(cfg.diffusion.beta_schedule, beta_start=cfg.diffusion.beta_start,
                                               beta_end=cfg.diffusion.beta_end,
                                               num_diffusion_timesteps=cfg.diffusion.num_diffusion_timesteps)).float()
    cond = getattr(cfg.data, "conditioning", "tissue")
    rows = []
    for split in ["val", "test"]:
        tr, held = get_tcga_datasets(cfg.data.scaler_type, conditioning=cond, eval_split=split)
        if split == "val":
            Xtr, ytr = tr.tensors
            idx = torch.randperm(len(Xtr), generator=torch.Generator().manual_seed(0))[:len(held)]
            rows.append(("train_subset", split_loss(model, Xtr[idx], ytr[idx], betas, draws, device)))
        rows.append((split, split_loss(model, *held.tensors, betas, draws, device)))
    return {name: (ps.mean().item(), ps.std().item() / np.sqrt(len(ps))) for name, ps in rows}, states[3]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", help="local run folder, e.g. /content/runs/cfg")
    ap.add_argument("--model", help="run name in the backup folder, with --from_backup")
    ap.add_argument("--from_backup", help="Drive folder under My Drive holding <model>/")
    ap.add_argument("--images", default="images", help="sample folder, e.g. images_g2 for a guided run")
    ap.add_argument("--losses", action="store_true", help="also compute train/val/test diffusion loss")
    ap.add_argument("--draws", type=int, default=20, help="noise draws per sample for --losses")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    backend = None
    if args.from_backup:
        assert args.model, "--model is required with --from_backup"
        args.run = args.run or f"/content/evaluation/{args.model}"
        backend = fetch(args.model, args.from_backup, args.run, args.images, args.losses)
    assert args.run, "give --run, or --model with --from_backup"
    name = args.model or os.path.basename(os.path.normpath(args.run))

    cfg = yaml.unsafe_load(open(os.path.join(args.run, "logs", "tcga", "config.yml")))
    img = os.path.join(args.run, "image_samples", args.images)
    gen = pd.read_csv(os.path.join(img, "samples.csv"), header=None).to_numpy(np.float32)
    lab = pd.read_csv(os.path.join(img, "samples_label.csv"), header=None).to_numpy()

    # label scheme the run was trained with (tissue: 24 classes, cancer: 33 cohorts); covariate
    # runs are checked against encode_covariates instead, so any one-hot scheme works for them
    lab_scheme = getattr(cfg.data, "conditioning", "tissue")
    lab_scheme = lab_scheme if lab_scheme in ("tissue", "cancer") else "tissue"
    tr, va = get_tcga_datasets(cfg.data.scaler_type, conditioning=lab_scheme, eval_split="val")
    _, te = get_tcga_datasets(cfg.data.scaler_type, conditioning=lab_scheme, eval_split="test")
    Xtr = tr.tensors[0].numpy(); Xho = np.vstack([va.tensors[0].numpy(), te.tensors[0].numpy()])
    mtr = load_tcga(split="train")
    mho = pd.concat([load_tcga(split="val"), load_tcga(split="test")], ignore_index=True)
    cond = check_sample_order(cfg, lab, mtr, tr.tensors[1].numpy())
    guidance = getattr(getattr(cfg, "cfg", None), "guidance", None) if cond == "covariates" else \
        getattr(getattr(cfg, "tissue_cfg", None), "guidance", None)
    print(f"\n=== {name} [{args.images}] | {cond}-conditioned, {cfg.data.scaler_type} scaling | "
          f"config guidance: {guidance} | {len(gen)} samples")

    rows = []
    add = lambda section, group, metric, value: rows.append(
        {"model": name, "images": args.images, "section": section, "group": group, "metric": metric, "value": value})

    # spread
    print(f"\nspread (std): generated {gen.std():.4f} | real train {Xtr.std():.4f}")
    add("spread", "all", "std_generated", float(gen.std())); add("spread", "all", "std_real", float(Xtr.std()))

    # memorisation
    d_gen = nn_dist(gen, Xtr, args.device)
    d_new = nn_dist(Xho, Xtr, args.device)
    thr = np.quantile(d_new, 0.05)
    copy_share = float((d_gen < thr).mean())
    print(f"\nmemorisation: {copy_share:.1%} of samples are closer to a training patient than 95% of real "
          f"new patients (no copying ~5%)")
    print(f"  median nearest-training-patient distance: generated {np.median(d_gen):.3f} | "
          f"real new patients {np.median(d_new):.3f} | closest sample {d_gen.min():.3f}")
    add("memorisation", "all", "copy_share", copy_share)
    add("memorisation", "all", "median_nn_generated", float(np.median(d_gen)))
    add("memorisation", "all", "median_nn_new_real", float(np.median(d_new)))
    add("memorisation", "all", "min_nn_generated", float(d_gen.min()))

    # Frechet, PCA-50 overall and PCA-10 per group (both fit on standardised real train)
    sc = StandardScaler().fit(Xtr)
    for K in (50, 10):
        pca = PCA(K, random_state=0).fit(sc.transform(Xtr))
        P = lambda X: pca.transform(sc.transform(X))
        Ptr, Pho, Pg = P(Xtr), P(Xho), P(gen)
        if K == 50:
            f_tr, f_ho, floor = calculate_fid(Pg, Ptr), calculate_fid(Pg, Pho), calculate_fid(Ptr, Pho)
            print(f"\nFrechet (PCA-50): generated vs train {f_tr:.2f} | generated vs new real {f_ho:.2f} | "
                  f"floor (real train vs new real) {floor:.2f}")
            add("frechet_pca50", "all", "gen_vs_train", f_tr); add("frechet_pca50", "all", "gen_vs_new", f_ho)
            add("frechet_pca50", "all", "floor", floor)
            continue
        bins_tr, bins_ho = pd.cut(mtr.age, AGE_BINS, labels=AGE_LABELS), pd.cut(mho.age, AGE_BINS, labels=AGE_LABELS)
        groups = [("all", np.ones(len(mtr), bool), np.ones(len(mho), bool)),
                  ("sex=female", (mtr.gender == 1).values, (mho.gender == 1).values),
                  ("sex=male", (mtr.gender == 0).values, (mho.gender == 0).values)]
        groups += [(f"race={r}", (mtr.race == r).values, (mho.race == r).values) for r in RACES_EVAL]
        groups += [(f"age={b}", (bins_tr == b).values, (bins_ho == b).values) for b in AGE_LABELS]
        print(f"\nFrechet by group (PCA-10) vs new real patients of the same group")
        print(f"{'group':<16}{'n_gen':>7}{'n_new':>7}{'generated':>11}{'floor':>9}{'ratio':>8}")
        for g, mt, mh in groups:
            ng, nh = int(mt.sum()), int(mh.sum())
            add("frechet_pca10_group", g, "n_generated", ng); add("frechet_pca10_group", g, "n_new_real", nh)
            if nh < 3 or ng < 3:
                print(f"{g:<16}{ng:>7}{nh:>7}{'n/a':>11}"); continue
            fg, fl = calculate_fid(Pg[mt], Pho[mh]), calculate_fid(Ptr[mt], Pho[mh])
            add("frechet_pca10_group", g, "gen_vs_new", fg); add("frechet_pca10_group", g, "floor", fl)
            flag = "  <- too few patients" if nh < MIN_GROUP else ""
            print(f"{g:<16}{ng:>7}{nh:>7}{fg:>11.2f}{fl:>9.2f}{fg / fl:>8.1f}{flag}")

    # diffusion losses
    if args.losses:
        losses, step = diffusion_losses(args.run, cfg, args.device, args.draws)
        pred = getattr(cfg.model, "prediction", "eps")
        print(f"\n{pred}-prediction loss of checkpoint step {step} (sum over genes, mean ± s.e.; "
              f"only comparable between runs with the same prediction target):")
        for split, (m, se) in losses.items():
            print(f"  {split:<13}{m:10.2f} ± {se:.2f}")
            add("loss", split, "mean", m); add("loss", split, "se", se)
            add("loss", split, f"objective_{pred}", 1)

    suffix = "" if args.images == "images" else f"_{args.images}"
    out = os.path.join(args.run, f"evaluation{suffix}.csv")
    pd.DataFrame(rows).to_csv(out, index=False)
    print(f"\nsaved {out}")
    if backend is not None:
        backend.upload(out, os.path.basename(out))
        print(f"uploaded to My Drive/{args.from_backup}/{args.model}/{os.path.basename(out)}")


if __name__ == "__main__":
    main()
