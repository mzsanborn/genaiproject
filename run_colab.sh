#!/bin/bash
# Baseline + CFG + No-CFG DDIM on Colab (fits a T4: ~63M params, fp16 autocast).
# Normally launched from colab/run_ddim.ipynb. By hand, in a Colab cell:
#   from google.colab import auth; auth.authenticate_user()     # Drive API access
#   !git clone -b cfg-demographics <repo-url> /content/genaiproject
#   %cd /content/genaiproject
#   !pip install -q pytorch_warmup
#   !bash run_colab.sh baseline      # or: cfg, demographics_no_cfg
#   !bash run_colab.sh baseline baseline_standard   # optional 2nd arg = run name (folders)
#
# Storage model (the standard pattern for ephemeral GPU machines):
#   * Training reads/writes ONLY Colab's local disk (EXP_ROOT, default /content/runs).
#   * Every ~20 min the latest checkpoint is uploaded to Google Drive through the
#     Drive API (My Drive/$BACKUP_ROOT/<model>/...). The upload only counts as done
#     when Drive has stored the file. Only the latest copy is kept; older ones are
#     permanently deleted, so each model uses ~1 GB of Drive (2 GB during an upload).
#   * Samples, metrics and logs are uploaded when the model finishes.
#   * We deliberately do NOT write into a mounted Drive folder: that mount uploads
#     asynchronously and silently stopped uploading on 2026-11-20.
#
# Resuming: re-running the same command resumes from the local checkpoint, or, on a
# fresh Colab machine, from the Drive backup; with neither it starts from scratch.
#   RESUME=0 bash run_colab.sh cfg   -> DELETE the local run and start over
#                                       (the Drive backup is replaced at the next upload)
#
# Data: newdata/data_RNAseq_RTCGA_L978/{train,val,test}_df_covariates.csv
# (primary tumors only, one sample per patient, 80/10/10 patient-level split).
set -e
cd "$(dirname "$0")"

WHICH=${1:-baseline}
NAME=${2:-$WHICH}   # run name: local folder $EXP_ROOT/$NAME and Drive folder $BACKUP_ROOT/$NAME
EXP_ROOT=${EXP_ROOT:-/content/runs}
BACKUP_ROOT=${BACKUP_ROOT:-genaiproject_backups_standard}   # folder under My Drive (runs with per-gene standard scaling; earlier maxabs runs are in genaiproject_backups)
BACKUP_BACKEND=${BACKUP_BACKEND:-drive}
BACKUP_EVERY_MIN=${BACKUP_EVERY_MIN:-20}
TIMESTEPS=${TIMESTEPS:-100}   # DDIM sampling steps (100 used for all reported runs)
GUIDANCE=${GUIDANCE:-}        # sampling guidance override; empty = config. See below.
SET=${SET:-}                  # config overrides, space-separated SECTION.KEY=VALUE (see main_ddim.py --set)

case "$WHICH" in
  baseline)            CONFIG=tcga_landmark_ddim_baseline.yml ;;  # tissue-conditioned replication
  demographics_no_cfg) CONFIG=tcga_landmark_ddim_no_cfg.yml ;;    # cancer type + sex + race + age, no CFG
  cfg)                 CONFIG=tcga_landmark_ddim_cfg.yml ;;       # cancer type + sex + race + age, CFG
  tissue_cfg) CONFIG=tcga_landmark_ddim_tissue_cfg.yml ;;    # cancer type ,CFG

  *) echo "usage: $0 baseline|cfg|demographics_no_cfg|tissue_cfg [run_name]"; exit 1 ;;
esac

# Guidance: GUIDANCE=2 -> joint CFG with w=2 (cfg models) or guidance scale 2 (tissue_cfg);
# GUIDANCE="race=2" or "race=2,sex=1.5" -> per-covariate CFG (cfg models only).
# Samples + metrics then go to image_samples/images_g<GUIDANCE> and
# logs/tcga/dict_res_metrics_5runs_images_g<GUIDANCE>.npy, so one trained model can be
# sampled at several guidance values without overwriting. Re-running a FINISHED run
# with GUIDANCE set skips training (it resumes at the end) and only samples.
SET_ARGS=()
for kv in $SET; do SET_ARGS+=(--set "$kv"); done
[ -n "$SET" ] && echo "Config overrides: $SET"
GUIDANCE_ARGS=()
if [ -n "$GUIDANCE" ]; then
  GUIDANCE_ARGS=(--guidance "$GUIDANCE" -i "images_g$(echo "$GUIDANCE" | tr '=,' '-_' | tr -d ' ')")
  echo "Sampling with guidance $GUIDANCE -> ${GUIDANCE_ARGS[3]}"
fi

# --- Finished already? (results for this sample folder are in the backup) -> skip.
IMG_NAME="images"; [ -n "$GUIDANCE" ] && IMG_NAME="${GUIDANCE_ARGS[3]}"
SUFFIX=""; [ "$IMG_NAME" != "images" ] && SUFFIX="_$IMG_NAME"
if [ "${SKIP_FINISHED:-1}" = "1" ] && python -c "
import sys; sys.path.insert(0, '.')
from src.generation.ddim.remote_backup import make_backend
sys.exit(0 if make_backend('$BACKUP_BACKEND', '$BACKUP_ROOT/$NAME').exists('logs/tcga/dict_res_metrics_5runs$SUFFIX.npy') else 1)
" 2>/dev/null; then
  echo "$NAME: already finished (results in My Drive/$BACKUP_ROOT/$NAME) - skipping. SKIP_FINISHED=0 to redo."
  exit 0
fi

# --- Run, retrying on failure. Every retry resumes from the latest checkpoint (local, or the
# Drive backup on a fresh machine), so a crash costs at most the steps since the last save.
RETRIES=${RETRIES:-3}
RESUME_FLAG="--resume_training"   # main_ddim.py falls back to a fresh start if no checkpoint exists
if [ "${RESUME:-1}" = "0" ]; then
  RESUME_FLAG=""
  echo "RESUME=0: starting $NAME ($WHICH) from scratch"
fi

attempt=0
while true; do
  attempt=$((attempt + 1))
  set +e
  # --with_best_params y : Lacan et al. tuned hyperparameters (overridable with SET=...)
  python main_ddim.py --config "$CONFIG" --with_best_params y \
      --exp "$EXP_ROOT/$NAME" --doc tcga --sample --fid \
      --timesteps "$TIMESTEPS" --eta 0 --ni --device "[0]" --device2 "cuda:0" $RESUME_FLAG \
      --backup "$BACKUP_ROOT/$NAME" --backup_backend "$BACKUP_BACKEND" --backup_every_min "$BACKUP_EVERY_MIN" \
      "${GUIDANCE_ARGS[@]}" "${SET_ARGS[@]}"
  status=$?
  set -e
  if [ $status -eq 0 ]; then echo "$NAME: finished OK"; exit 0; fi
  if [ $attempt -gt $RETRIES ]; then echo "$NAME: FAILED $attempt times (exit $status) - giving up"; exit $status; fi
  echo "$NAME: failed (exit $status); retry $attempt/$RETRIES in 60s, resuming from the latest checkpoint"
  RESUME_FLAG="--resume_training"
  sleep 60
done
