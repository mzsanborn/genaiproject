#!/bin/bash
# Overnight queue (2026-12-01/02), local RTX 3070. Every run writes to a NEW folder; nothing existing
# is overwritten. Each training is retried once (resuming) if it fails; failures are logged and the
# queue moves on. Status lines go to stdout (queue.log); per-run logs next to the run folders.
REPO="c:/Users/Emma/Courses/10723/genaiproject"
PY="$REPO/.venv/Scripts/python"
OUT="c:/Users/Emma/Courses/10723/genaiproject_runs/overnight"
BK="H:/My Drive/genaiproject_backups_standard"
cd "$REPO" || exit 1
REG="model.d_layers=[2048,2048] model.dropout=0.3 optim.optimizer=AdamW optim.weight_decay=0.01 training.n_epochs=2500"
ADOPT="$REG model.time_embed=film model.prediction=v"
log() { echo "[$(date +%H:%M:%S)] $*"; }

main_ddim() {  # name config sets seed [guidance]
  local n=$1 cfgf=$2 sets=$3 seed=$4 g=$5 args=()
  for kv in $sets; do args+=(--set "$kv"); done
  if [ -n "$g" ]; then args+=(--guidance "$g" -i "images_g$(echo "$g" | tr '=,' '-_')"); fi
  "$PY" main_ddim.py --config "$cfgf" --with_best_params y --exp "$OUT/$n" --doc tcga --sample --fid \
    --timesteps 100 --eta 0 --ni --device "[0]" --device2 "cuda:0" --resume_training --seed "$seed" \
    --backup "$BK/$n" --backup_backend local --backup_every_min 10 "${args[@]}" >> "$OUT/$n${g:+_g$g}.log" 2>&1
}
train() {  # name config sets seed
  local n=$1
  if [ -f "$OUT/$n/logs/tcga/dict_res_metrics_5runs.npy" ]; then log "SKIP $n (already finished)"; return 0; fi
  for attempt in 1 2; do
    main_ddim "$@" && { log "TRAINED $n"; return 0; }
    log "FAILED $n attempt $attempt (see $n.log); $( [ $attempt = 1 ] && echo 'retrying, resuming from checkpoint' || echo 'giving up' )"
    sleep 30
  done
  return 1
}
evaluate() {  # name [images]
  local n=$1 im=${2:-images} sfx="" ok=1
  [ "$im" != images ] && sfx="_$im"
  [ -d "$OUT/$n/image_samples/$im" ] || { log "EVAL SKIPPED $n [$im]: no samples"; return 1; }
  if [ "$im" = images ]; then
    "$PY" evaluate_samples.py --run "$OUT/$n" --losses --device cuda >> "$OUT/$n.eval.log" 2>&1 || ok=0
    "$PY" diagnose_model.py --run "$OUT/$n" --device cuda --n 1024 >> "$OUT/$n.eval.log" 2>&1 || ok=0
  else
    "$PY" evaluate_samples.py --run "$OUT/$n" --images "$im" --device cuda >> "$OUT/$n.eval.log" 2>&1 || ok=0
  fi
  "$PY" reverse_validation.py --run "$OUT/$n" --images "$im" --runs 5 --device cuda >> "$OUT/$n.eval.log" 2>&1 || ok=0
  for f in "evaluation$sfx.csv" "reverse_validation$sfx.csv" diagnostics.csv; do
    [ -f "$OUT/$n/$f" ] && cp "$OUT/$n/$f" "$BK/$n/" 2>/dev/null
  done
  [ $ok = 1 ] && log "EVALUATED $n [$im]" || log "EVAL PROBLEM $n [$im] (see $n.eval.log)"
}
pair() {  # trains two runs in parallel then evaluates both: "name|config|seed" x2
  local a=$1 b=$2
  IFS='|' read -r na ca sa <<< "$a"; IFS='|' read -r nb cb sb <<< "$b"
  train "$na" "$ca" "$ADOPT_OR" "$sa" & local pa=$!
  [ -n "$nb" ] && { train "$nb" "$cb" "$ADOPT_OR" "$sb" & }
  wait
  evaluate "$na"; [ -n "$nb" ] && evaluate "$nb"
}

log "QUEUE START"
# ---- 1. Stage B: four models, adopted design (FiLM + v on the regularised setup)
ADOPT_OR="$ADOPT"
pair "baseline_B|tcga_landmark_ddim_baseline.yml|1234" "demographics_no_cfg_B|tcga_landmark_ddim_no_cfg.yml|1234"
pair "cfg_B|tcga_landmark_ddim_cfg.yml|1234" "tissue_cfg_B|tcga_landmark_ddim_tissue_cfg.yml|1234"
log "STAGE B DONE"

# ---- 2. Guided sampling (no retraining) for the two CFG models
for g in 1.5 2 3 race=2; do
  if [ -f "$OUT/cfg_B/logs/tcga/dict_res_metrics_5runs.npy" ]; then
    main_ddim cfg_B tcga_landmark_ddim_cfg.yml "$ADOPT" 1234 "$g" && log "GUIDED cfg_B g=$g" || log "GUIDED FAILED cfg_B g=$g"
    evaluate cfg_B "images_g$(echo "$g" | tr '=,' '-_')"
  fi
done
for g in 1.5 2 3; do
  if [ -f "$OUT/tissue_cfg_B/logs/tcga/dict_res_metrics_5runs.npy" ]; then
    main_ddim tissue_cfg_B tcga_landmark_ddim_tissue_cfg.yml "$ADOPT" 1234 "$g" && log "GUIDED tissue_cfg_B g=$g" || log "GUIDED FAILED tissue_cfg_B g=$g"
    evaluate tissue_cfg_B "images_g$g"
  fi
done
log "GUIDANCE DONE"

# ---- 3. Seed replicates (new seeds 2, 3; the originals used seed 1234)
ADOPT_OR="$ADOPT"
pair "cfg_F_film_v_s2|tcga_landmark_ddim_cfg.yml|2" "cfg_F_film_v_s3|tcga_landmark_ddim_cfg.yml|3"
ADOPT_OR="$REG model.prediction=x0"
pair "cfg_F_scalar_x0_s2|tcga_landmark_ddim_cfg.yml|2" "cfg_F_scalar_x0_s3|tcga_landmark_ddim_cfg.yml|3"
log "REPLICATES DONE"

git -C "$REPO" checkout -q -- src/generation/ddim/results/results_ddim.csv 2>/dev/null
touch "$OUT/QUEUE_DONE"
log "QUEUE DONE"
