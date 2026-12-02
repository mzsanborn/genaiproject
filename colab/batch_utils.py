"""
Self-recovering batch runner for Colab (used by colab/new_batch.ipynb).

run_until_done(spec) is idempotent: call it again after a disconnect / runtime reset and it
picks up where things stand, using the Drive backups as the source of truth:
  * finished runs (final metrics in the backup) are skipped,
  * runs that are not running are (re)launched, resuming from their latest checkpoint
    (local, or the Drive backup on a fresh machine); at most `max_parallel` at a time,
  * each finished run is evaluated once (evaluate_samples.py + reverse_validation.py);
    evaluation is skipped if its CSVs are already in the backup.
Inside a session, run_colab.sh also retries a crashed run (RETRIES, default 3).
"""
import os
import re
import subprocess
import sys
import time
from collections import Counter

REPO = "/content/genaiproject"
RUNS = "/content/runs"
BACKUP = "genaiproject_backups_standard"
if REPO not in sys.path:
    sys.path.insert(0, REPO)


def _backend(name):
    from src.generation.ddim.remote_backup import make_backend
    return make_backend("drive", f"{BACKUP}/{name}")


def finished(name, images="images"):
    suffix = "" if images == "images" else f"_{images}"
    return _backend(name).exists(f"logs/tcga/dict_res_metrics_5runs{suffix}.npy")


def evaluated(name, images="images"):
    suffix = "" if images == "images" else f"_{images}"
    be = _backend(name)
    return be.exists(f"evaluation{suffix}.csv") and (images != "images" or be.exists("reverse_validation.csv"))


def running(name):
    """True if this run's training/sampling process (or its retry wrapper) is alive."""
    out = subprocess.run(["pgrep", "-af", "main_ddim.py|run_colab.sh"], capture_output=True, text=True).stdout
    pat = re.compile(rf"(--exp {re.escape(RUNS)}/{re.escape(name)}\s|run_colab\.sh \S+ {re.escape(name)}(\s|$))")
    return any(pat.search(line) and "pgrep" not in line for line in out.splitlines())


def launch(name, which, overrides="", guidance=""):
    os.makedirs(RUNS, exist_ok=True)
    env = f"RESUME=1 BACKUP_ROOT={BACKUP}"
    if overrides:
        env += f" SET='{overrides}'"
    if guidance:
        env += f" GUIDANCE='{guidance}'"
    cmd = f"cd {REPO} && {env} bash run_colab.sh {which} {name} >> {RUNS}/{name}.log 2>&1"
    subprocess.Popen(["nohup", "bash", "-c", cmd], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                     start_new_session=True)
    print(f"  launched {name} ({which})")


def _last(name, pred):
    log = f"{RUNS}/{name}.log"
    if not os.path.exists(log):
        return ""
    with open(log, "rb") as f:
        f.seek(0, os.SEEK_END); f.seek(max(0, f.tell() - 300_000))
        lines = f.read().decode(errors="ignore").splitlines()
    hits = [l for l in lines if pred(l)]
    return hits[-1] if hits else ""


def progress(name):
    step = _last(name, lambda l: "epoch:" in l and "step:" in l)
    val = _last(name, lambda l: "val loss" in l and not l.startswith("INFO:root"))
    err = _last(name, lambda l: "Traceback" in l or "FAILED" in l or "failed (exit" in l)
    s = re.sub(r"^.*? - (epoch:)", r"\1", step)[:70] if step else "no training output yet"
    if val:
        s += " | " + re.sub(r"^.*? - ", "", val)[:60]
    if err:
        s += " | last problem: " + err[-80:]
    return s


def evaluate(name, images="images"):
    print(f"\n######## evaluating {name} [{images}]")
    args = [sys.executable, "evaluate_samples.py", "--model", name, "--from_backup", BACKUP, "--images", images]
    if images == "images":
        args.append("--losses")
    subprocess.run(args, cwd=REPO)
    if images == "images":
        subprocess.run([sys.executable, "reverse_validation.py", "--model", name, "--from_backup", BACKUP,
                        "--runs", "5"], cwd=REPO)


def run_until_done(spec, max_parallel=3, poll_s=300, max_launches=4, do_evaluate=True):
    """
    spec: {run_name: (model, "SECTION.KEY=VALUE ..." overrides)}.
    Blocks until every run is finished (and evaluated). Safe to re-run at any time.
    """
    launches = Counter()
    while True:
        state = {n: ("finished" if finished(n) else "running" if running(n) else "waiting") for n in spec}
        active = sum(s == "running" for s in state.values())
        for n, (which, overrides) in spec.items():
            if state[n] == "waiting" and active < max_parallel:
                if launches[n] >= max_launches:
                    state[n] = "GAVE UP"
                    continue
                launch(n, which, overrides)
                launches[n] += 1; active += 1; state[n] = "running"
        if do_evaluate:
            for n in spec:
                if state[n] == "finished" and not evaluated(n):
                    evaluate(n)
        print(time.strftime("\n[%H:%M:%S]"))
        for n in spec:
            print(f"  {n:<26}{state[n]:<9} {progress(n) if state[n] == 'running' else ''}")
        if all(s in ("finished", "GAVE UP") for s in state.values()):
            gave_up = [n for n, s in state.items() if s == "GAVE UP"]
            print("\nALL DONE." + (f" Gave up on: {gave_up} (see /content/runs/<name>.log)" if gave_up else ""))
            return state
        time.sleep(poll_s)


def summarize(names):
    """One row per run: best val loss, memorisation, Frechet, reverse validation."""
    import pandas as pd
    rows = []
    for n in names:
        be, d = _backend(n), f"/content/summary/{n}"
        row = {"run": n}
        if be.download("evaluation.csv", f"{d}/evaluation.csv"):
            ev = pd.read_csv(f"{d}/evaluation.csv")
            g = lambda sec, grp, met: ev[(ev.section == sec) & (ev.group == grp) & (ev.metric == met)].value
            for col, key in [("copy_share", ("memorisation", "all", "copy_share")),
                             ("frechet50_vs_new", ("frechet_pca50", "all", "gen_vs_new")),
                             ("frechet50_floor", ("frechet_pca50", "all", "floor")),
                             ("val_loss", ("loss", "val", "mean")), ("train_loss", ("loss", "train_subset", "mean")),
                             ("std_gen", ("spread", "all", "std_generated"))]:
                v = g(*key); row[col] = round(float(v.iloc[0]), 4) if len(v) else None
        if be.download("reverse_validation.csv", f"{d}/rv.csv"):
            rv = pd.read_csv(f"{d}/rv.csv")
            for setting in ("TSTR", "TRTR"):
                for m in ("cancer_acc", "race_bal_acc", "age_mae"):
                    v = rv[(rv.setting == setting) & (rv.metric == m)].value
                    row[f"{setting}_{m}"] = round(float(v.mean()), 3) if len(v) else None
        if be.download("logs/tcga/val_loss.csv", f"{d}/val_loss.csv"):
            vl = pd.read_csv(f"{d}/val_loss.csv").drop_duplicates("step", keep="last")
            best = vl.loc[vl.val_loss.idxmin()]
            row["best_val"] = round(float(best.val_loss), 2); row["best_val_step"] = int(best.step)
            row["final_val"] = round(float(vl.val_loss.iloc[-1]), 2)
        rows.append(row)
    df = pd.DataFrame(rows).set_index("run")
    with pd.option_context("display.width", 250, "display.max_columns", 50):
        print(df.T)
    return df
