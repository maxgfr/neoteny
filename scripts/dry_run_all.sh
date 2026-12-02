#!/usr/bin/env bash
# Gate J0 (SPEC §4 M0): every job script of jobs/ runs end to end at fixture size, including a
# resume after a kill (NEOTENY_KILL_AFTER makes a job exit with code 99 right after a checkpoint,
# as a preemption would; the relaunch must continue from it and end where an uninterrupted run
# ends). Seconds per job on a laptop CPU; no download (the fixture data is built by a program).
#
#     scripts/dry_run_all.sh [ROOT]          # default runs/j0; PY overrides the interpreter
#
# Writes ROOT/out/j0.json and prints "J0 PASS" or exits non-zero.
set -euo pipefail
ROOT=${1:-runs/j0}
PY=${PY:-"uv run python"}
DATA=$ROOT/data
OUT=$ROOT/out
rm -rf "$ROOT"
mkdir -p "$OUT"
LOG=$OUT/j0.log
C="--data $DATA --tokenizer-name tokenizer-fixture --out-root $OUT --gates-sha256 unregistered"
T0=$(date +%s)

step() { echo "== $*" | tee -a "$LOG"; }
run() { "$@" >>"$LOG" 2>&1 || { echo "FAILED: $*"; tail -40 "$LOG"; exit 1; }; }
killed() {  # killed <stage:value> cmd...: the command must die with code 99 after that checkpoint
  local spec=$1; shift
  set +e; NEOTENY_KILL_AFTER=$spec "$@" >>"$LOG" 2>&1; local rc=$?; set -e
  [ "$rc" -eq 99 ] || { echo "FAILED: expected a kill after $spec, got exit code $rc: $*"; tail -40 "$LOG"; exit 1; }
}

step "fixture data"
run $PY -m neoteny.fixture --out "$DATA"

GEST="$C --size fixture --steps 8 --ckpt-every 4 --n-human 4 --n-episode 4 --seq-len 64 --store-start 16 --store-end 32 --warmup 2"
step "gestate.py: straight run, then killed after step 4 and resumed"
run $PY jobs/gestate.py $GEST --run gest
killed step:4 $PY jobs/gestate.py $GEST --run gest_kill
run $PY jobs/gestate.py $GEST --run gest_kill
CK=$OUT/gest/seed0/ckpt_8.pt

step "smoke.py"
run $PY jobs/smoke.py $C --run smoke --size fixture --minutes 0.05 --n-human 4 --n-episode 4 --seq-len 64 --store-size 32 \
  --eval-facts 16 --fold-steps 2 --fold-pebbles 8 --day-events 8

step "eval_g0.py: killed after the first checkpoint and resumed"
G0="$C --run gest --ckpts 2,4,6,8 --store-size 32 --n-facts 16 --canon 16 --pairs 16 --blimp 50 --ppl-tokens 2048"
killed ckpt:2 $PY jobs/eval_g0.py $G0
run $PY jobs/eval_g0.py $G0

TW="$C --size fixture --human-tokens-matched --main-steps 8 --main-n-human 4 --n-human 4 --seq-len 64 --ckpt-every 1 --warmup 1"
step "twin.py: killed after step 1 and resumed, then G0t against the main run"
killed step:1 $PY jobs/twin.py $TW --run twin
run $PY jobs/twin.py $TW --run twin --main-ckpt "$OUT/gest/seed0/ckpt_2.pt" --eval-blimp 50 --eval-ppl-tokens 2048

step "thresholds.py"
run $PY jobs/thresholds.py $C --run thr --ckpt "$CK" --n-facts 32 --store-size 32 --pairs 32 --days 2 --probes-per-class 8

step "fold_dose.py (G1 grid): killed after the first configuration and resumed"
G1="$C --run g1 --ckpt $CK --gates $OUT/thr/gates.derived.yaml --grid fixture --n-facts 8 --canon 8 --blimp 20"
killed config:1 $PY jobs/fold_dose.py $G1
run $PY jobs/fold_dose.py $G1

step "m5a.py (exploratory, issue #26): confirmation, then nights killed after night 1 and resumed"
M5A="$C --ckpt $CK --gates $OUT/thr/gates.derived.yaml --fixture"
run $PY jobs/m5a.py $M5A --run m5a_confirm --mode confirm --configs V2_s400_full_generative_b0.5_sh0.25 --seeds 0 1
killed night:1 $PY jobs/m5a.py $M5A --run m5a_nights --mode nights
run $PY jobs/m5a.py $M5A --run m5a_nights --mode nights

step "m5a.py (exploratory, issue #36): the anchor's Fisher, then a grid of variants killed after night 1, resumed, and continued"
N36="$M5A --ppl-raw --guard-em 1.5 --guard-blimp 2 --configs V2_s400_full_stored_b0.5_sh0.25 --fisher $OUT/nights36/fisher.pt"
run $PY jobs/m5a.py $N36 --run nights36 --mode fisher --habits "$OUT/m5a_nights/habit_state-01.pt"
killed night:1 $PY jobs/m5a.py $N36 --run nights36 --mode grid --nights 2 --variants E1:ewc=1 P1:pn,mn=0.05 PE:pn,mn=0.05,ewc=1
run $PY jobs/m5a.py $N36 --run nights36 --mode grid --nights 2 --variants E1:ewc=1 P1:pn,mn=0.05 PE:pn,mn=0.05,ewc=1
run $PY jobs/m5a.py $N36 --run nights36 --mode grid --nights 3 --variants E1:ewc=1

# The pilot reads gates.final.yaml; on an untrained fixture no pebble earns at the derived ε, so the
# dry run overrides a few constants to exercise every path (plumbing only).
PIL="$C --ckpt $CK --gates $OUT/g1/gates.final.yaml --nights 3 --M 4 --eval-nights 1,3 --fixture \
  --override epsilon=0.001 --override returns_required=1 --override live_cap=24 --override reserve_cap=48"
step "pilot.py, every arm, 4 processes: killed after night 1 and resumed"
killed night:1 $PY jobs/pilot.py $PIL --run pilot --procs 4 --arms all
run $PY jobs/pilot.py $PIL --run pilot --procs 4 --arms all
step "pilot.py, reference run without a kill (A, B', mass, F-lex; one process)"
run $PY jobs/pilot.py $PIL --run pilot_ref --procs 1 --arms "A,B',mass,F-lex"
step "pilot.py split: days in this process, each night (and its evaluation) in its own process, as M5 runs them"
run $PY jobs/pilot.py $PIL --run pilot_split --procs 1 --arms "A,B',mass,F-lex" --night-runner local --night-procs 1

step "pilot.py, the exploratory night of issue #37 (arms A, B, B', C), with the Fisher anchor; then its report"
run $PY jobs/pilot.py $PIL --run pilot_x --procs 2 --arms "A,B,B',C" --recipe x --views 2 --steps 2 --capacity full \
  --nights 2 --eval-nights 1,2 --ewc-lambda 1 --fisher "$OUT/nights36/fisher.pt" --tau-open 0.5
run $PY jobs/pilot_x_report.py --runs "$OUT/pilot_x" --arms "A,B,B',C" --night 2 --eval-nights 1,2 --boot 100 \
  --out "$OUT/pilot_x/report.json"

step "pilot.py on the control stream (A and B')"
run $PY jobs/pilot.py $PIL --run pilot_control --procs 2 --arms "A,B'" --stream dev_control --nights 2 --eval-nights 2

step "checks"
run $PY scripts/j0_check.py "$OUT" --seconds $(( $(date +%s) - T0 ))
cat "$OUT/j0.json"
echo "J0 PASS"
