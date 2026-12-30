#!/usr/bin/env bash
# One-time setup of a fresh GPU node for scripts/playground.sh. Idempotent; every step that is already done is
# skipped, and the independent steps run in parallel (each logs to $AGENT_UI_LOGS/setup-<step>.log):
#   models   the selected Amazon-FAR Ora policy and optional DFlash2 drafter
#            from Hugging Face, or models supplied via a local directory or S3 prefix
#   sglang   the frozen envs/sglang lockfile, playground dependencies and native Ora support
#   ora  the abc-rigor submodule, then `uv sync` envs/abc-sim (MuJoCo, abc_sim, mink, viser)
#   assets   the sim scene meshes every task loads (abc-rigor prepare.py, one package per process, in parallel), from
#            SIM_ASSETS_URI (playground.env: a directory or an s3:// prefix of the package tarballs) or else the
#            public mirror in the abc-rigor asset manifest; each tarball is sha256-checked
#   mjshare  build the shared-scene helper once (stations/mjshare, gcc) into the scene cache dir
#   tools    apt: tmux gcc git, EGL (libegl1 libgl1 libopengl0), libglib2.0-0 (cv2), libvulkan1 (3D view) (if missing) · uv
#   flashrt  (--flashrt) `uv sync` envs/flashrt, then envs/flashrt/install.sh: FlashRT and FlashRT-Nexus at the pinned
#            commits and FlashRT's kernel library for this node's GPUs, compiled here (needs the CUDA 13 toolkit: nvcc);
#            for serving/flashrt (RTX 50 / RTX PRO 6000 Blackwell, H100 / H200, A100 / A800, Jetson AGX Thor)
#   real     (--real) `uv sync` envs/yam-hardware (i2rt arms, RealSense, the C control stack) for the yam_real station,
#            then a window (the terminal without a display) to pick this station's 2 CAN adapters and 3 cameras into
#            its gitignored playground.env (YAM_CAMERA_*, YAM_CAN_*; ora/robot/devices.py). Alone it sets up only
#            that: a robot station needs neither the sim env nor the model server.
#   voice    (--voice) `uv sync` envs/voice (faster-whisper + Kokoro: live dictation and the spoken replies; playground.sh
#            then starts one voice worker for every tab)
#
#   scripts/playground_setup.sh               # models + SGLang runtime + the sim stations + UI
#   scripts/playground_setup.sh --models-only --precision mixed # mixed policy and drafter
#   scripts/playground_setup.sh --skip-models # use existing exports (also --skip-policy or --skip-drafter)
#   scripts/playground_setup.sh --station-only # simulation and UI with a remote model
#   scripts/playground_setup.sh --server-only --sglang # standalone SGLang model and runtime
#   scripts/playground_setup.sh --server-only --flashrt  # standalone FlashRT server with the card's pair (FP8 on
#                                                        # H100 / H200; NVFP4 on RTX 5090 / RTX PRO 6000 Blackwell,
#                                                        # Jetson AGX Thor and A100 / A800)
#   scripts/playground_setup.sh --flashrt                # FlashRT playground
#   scripts/playground_setup.sh --server-only --flashrt --given-policy DIR  # FlashRT with the policy in DIR: no policy
#                                                        # download, the drafter of that policy's pair
#   scripts/playground_setup.sh --lmms                 # image evaluator and Ora SGLang
#   scripts/playground_setup.sh --lmms --molmoact2     # image evaluator and MolmoAct2 vLLM
#   scripts/playground_setup.sh --real                 # the YAM box: the real station's venv (the model runs elsewhere)
#   scripts/playground_setup.sh --real --sglang        # also serve SGLang on the YAM machine
# Env (or playground.env): CHECKPOINT_URI · DRAFTER_URI · MODELS_DIR (.cache/models) · SIM_ASSETS_URI · AWS credentials for s3:// sources · AGENT_UI_LOGS.
set -euo pipefail
ROOT=$(cd "$(dirname "$0")/.." && pwd)
ENV_FILE=${PLAYGROUND_ENV:-$ROOT/playground.env}  # storage locations and credentials (playground.env.example)
# shellcheck source=/dev/null
if [ -f "$ENV_FILE" ]; then set -a; . "$ENV_FILE"; set +a; fi
MDIR=${MODELS_DIR:-$ROOT/.cache/models}
OM=$ROOT
FLASHRT=0 REAL=0 VOICE=0 SGLANG=0 LMMS=0 MOLMO=0 MODELS_ONLY=0 SKIP_MODELS=0
STATION_ONLY=0 SERVER_ONLY=0 SKIP_POLICY=0 SKIP_DRAFTER=0 GIVEN_POLICY=""
unset PRECISION
while (($#)); do
  case $1 in
    --sglang) SGLANG=1; shift ;; --real) REAL=1; shift ;; --voice) VOICE=1; shift ;;
    --flashrt) FLASHRT=1; shift ;;
    --models-only) MODELS_ONLY=1; shift ;; --skip-models) SKIP_MODELS=1; shift ;;
    --station-only) STATION_ONLY=1; shift ;; --server-only) SERVER_ONLY=1; shift ;;
    --precision) PRECISION=$2; shift 2 ;;
    --skip-policy) SKIP_POLICY=1; shift ;; --skip-drafter) SKIP_DRAFTER=1; shift ;;
    --given-policy) GIVEN_POLICY=$2 SKIP_POLICY=1; shift 2 ;;  # --flashrt: the server's policy (playground.sh --checkpoint)
    --lmms) LMMS=1; shift ;; --molmoact2) MOLMO=1; shift ;;
    -h | --help) sed -n '2,/^set -e/{/^set -e/!p}' "$0"; exit 0 ;; *) echo "unknown option $1" >&2; exit 2 ;;
  esac
done
export PATH=$HOME/.local/bin:$PATH
t0=$(date +%s)
fetch_dir() (
  local source=$1 dest=$2 parent staging
  parent=$(dirname "$dest")
  mkdir -p "$parent"
  exec 9>"$dest.install.lock"
  flock -x 9
  if [[ -L $dest ]]; then fail "$dest is a symlink. Choose a separate MODELS_DIR for these weights."; fi
  if [[ -f $dest/.complete && -s $dest/model.safetensors && -s $dest/config.json ]]; then echo "$dest: present"; return; fi
  if [[ -d $dest ]]; then
    staging=$dest  # Resume older installs that wrote directly to their destination.
  else
    staging=$(mktemp -d "$parent/.model-XXXXXXXX")
    trap 'rm -rf -- "$staging"' EXIT
  fi
  case $source in
    s3://*) aws s3 sync --only-show-errors --exclude "eval/*" "$source" "$staging" ;;
    *) if [[ $(realpath "$source") != "$(realpath "$staging")" ]]; then cp -a "${source%/}/." "$staging/"; fi ;;
  esac
  [[ -s $staging/model.safetensors && -s $staging/config.json ]] || fail "missing weights or config in $source"
  if [[ -f $staging/SHA256SUMS ]]; then (cd "$staging" && sha256sum -c --quiet --ignore-missing SHA256SUMS); fi
  touch "$staging/.complete"
  if [[ $staging != "$dest" ]]; then mv -T "$staging" "$dest"; fi
  echo "$dest: done"
)
models() {
  local precision
  for precision in "${precisions[@]}"; do model_pair "$precision"; done
}
flashrt_reads() { ((FLASHRT)) && [[ " ${FLASHRT_PRECISIONS[*]-} " == *" $1 "* ]]; }  # FlashRT serves this pair here
flashrt_own() { flashrt_reads "$1" && [[ " ${SHARED[*]-} " != *" $1 "* ]]; }  # ... and no other engine of this run
pair_sources() {  # pair_sources <precision>: the caller's policy, draft (directory names), policy_uri, draft_uri, own
  policy=policy draft=dflash2 policy_uri=${CHECKPOINT_URI:-} draft_uri=${DRAFTER_URI:-} own=0
  if [[ $1 == fp8 ]]; then policy=policy-fp8; draft=dflash2-fp8; fi
  if [[ $1 == mixed ]]; then policy=policy-nvfp4; draft=dflash2-nvfp4; policy_uri=${MIXED_CHECKPOINT_URI:-}; fi
  if flashrt_own "$1"; then
    # A pair only FlashRT reads in this run. Generic sources and the earlier combined repository can be BF16 and
    # belong to SGLang. FlashRT serves the pinned pre-quantized releases (MIXED_CHECKPOINT_URI for an NVFP4 policy).
    [[ $1 == mixed ]] || policy_uri=""
    draft_uri="" own=1
  elif ! flashrt_reads "$1"; then
    # Keep explicitly installed local sources usable in an existing cache. (Not for a pair FlashRT also reads:
    # it needs the precision's own directories; the sources stay the other engine's and flashrt_pair says whether
    # FlashRT can share what they install.)
    if ((!LMMS)) && [[ $policy == policy-fp8 && -z $policy_uri && ! -e $MDIR/$policy && ! -L $MDIR/policy && -s $MDIR/policy/model.safetensors ]]; then policy=policy; fi
    if [[ $draft != dflash2 && -z $draft_uri && ! -e $MDIR/$draft && ! -L $MDIR/dflash2 && -s $MDIR/dflash2/model.safetensors ]]; then draft=dflash2; fi
  fi
}
model_pair() {
  local policy draft policy_uri draft_uri own name uri
  pair_sources "$1"
  local names=() hub=()
  ((SKIP_POLICY)) || names+=("$policy")
  ((SKIP_DRAFTER || LMMS)) || names+=("$draft")
  for name in "${names[@]}"; do
    uri=$policy_uri
    [[ $name != "$draft" ]] || uri=$draft_uri
    if [[ -n $uri ]]; then
      if [[ $(readlink "$MDIR/$name" 2>/dev/null || true) == ".current/$name" ]]; then
        fail "$MDIR/$name points into the Hugging Face snapshot. Use a separate MODELS_DIR for local or S3 exports."
      fi
      fetch_dir "$uri" "$MDIR/$name"
    elif [[ ! -L "$MDIR/$name" && -s "$MDIR/$name/model.safetensors" && -s "$MDIR/$name/config.json" ]]; then
      echo "Using local $MDIR/$name"
    else
      hub+=("$name")
    fi
  done
  if ((${#hub[@]})); then
    local args=(--models-dir "$MDIR" --components "${hub[@]}")
    if ((!own)); then
      [ -z "${PLAYGROUND_HF_REPO:-}" ] || args+=(--repo "$PLAYGROUND_HF_REPO")
      [ -z "${PLAYGROUND_HF_REVISION:-}" ] || args+=(--revision "$PLAYGROUND_HF_REVISION")
    fi
    env -u UV_PROJECT_ENVIRONMENT -u VIRTUAL_ENV uv run --no-config --script "$ROOT/scripts/playground_models.py" "${args[@]}"
  fi
  if flashrt_reads "$1"; then flashrt_pair "$1" installed; fi
}
env_file_note() {  # playground.env is read after the command line: a MODELS_DIR given there wins
  if [[ -f $ENV_FILE ]] && grep -Eq '^[[:space:]]*(export[[:space:]]+)?MODELS_DIR=' "$ENV_FILE"; then
    echo " MODELS_DIR is set in $ENV_FILE, which is read last: change it there, or name another file with PLAYGROUND_ENV."
  fi
}
own_directory() {  # how FlashRT's pair gets a models directory of its own, on this node
  echo "Install FlashRT's pair into a directory of its own: MODELS_DIR=<directory> scripts/playground_setup.sh --flashrt. Use the same MODELS_DIR when launching FlashRT.$(env_file_note)"
}
check_flashrt_fallback() {
  # With no path override, playground.sh prefers a precision-specific file over the unsuffixed one.
  if [[ -f $MDIR/$1/model.safetensors && ! -f $MDIR/$2/model.safetensors ]]; then
    fail "Installing $MDIR/$2 would make SGLang select it instead of $MDIR/$1. $(own_directory)"
  fi
}
flashrt_pair() {  # flashrt_pair <fp8|mixed> <existing|installed>: the directories FlashRT's launcher reads
  # FlashRT serves pre-quantized pairs and does not quantize when it loads. SGLang can also keep BF16 weights
  # under these names (CHECKPOINT_URI / DRAFTER_URI installs, the earlier combined repository).
  local policy draft policy_uri draft_uri own check=() kept=() item dir uri rc=0 what="$MDIR does not hold"
  pair_sources "$1"
  ((SKIP_POLICY)) || check+=("policy=$MDIR/$policy")
  ((SKIP_DRAFTER)) || check+=("drafter=$MDIR/$draft")
  if [[ $2 == existing ]]; then  # before anything is installed: what the install will leave in these directories
    # Mixed always selects policy-nvfp4, but both precisions fall back to dflash2.
    if [[ $1 == fp8 ]] && ((!SKIP_POLICY)); then check_flashrt_fallback policy "$policy"; fi
    ((SKIP_DRAFTER)) || check_flashrt_fallback dflash2 "$draft"
    for item in ${check[@]+"${check[@]}"}; do
      dir=${item#*=} uri=$policy_uri
      [[ ${item%%=*} == policy ]] || uri=$draft_uri
      if [[ -n $uri && ! -f $dir/.complete ]]; then
        # the other engine's source fills (or completes) this directory: a local one can be read before it is copied
        [[ $uri == s3://* || ! -d $uri ]] || { kept+=("${item%%=*}=$uri"); what="The other engine's source is not"; }
      elif [[ -e $dir/model.safetensors ]]; then
        kept+=("$item")  # a cache: kept as it is
      fi
    done
    check=(${kept[@]+"${kept[@]}"})
  fi
  ((${#check[@]})) || return 0
  env -u UV_PROJECT_ENVIRONMENT -u VIRTUAL_ENV uv run --no-config --script "$ROOT/serving/flashrt/checkpoints.py" "$1" "${check[@]}" || rc=$?
  ((rc)) || return 0
  ((rc == 1)) || fail "cannot check $MDIR for FlashRT: serving/flashrt/checkpoints.py did not run (uv run: exit $rc)"
  fail "$what the weights FlashRT serves at --precision $1 (above).$(env_file_note)"  # (the line above says what to do)
}
ora() { uv_env envs/abc-sim "import mujoco, abc_sim; print('mujoco', mujoco.__version__)"; }

lmms_eval() { uv_env envs/lmms-eval "import lmms_eval, ora_lmms_eval"; }
molmoact2() {
  local args=()
  ((SKIP_MODELS)) && args+=(--skip-models)
  MODELS_DIR="$MDIR" bash "$ROOT/scripts/eval/molmoact2_vllm/setup.sh" "${args[@]}"
}

uv_env() {  # uv_env <envs/NAME> <import check>: exactly its uv.lock, the interpreter next to the checkouts (as ora)
  export UV_PYTHON_INSTALL_DIR=${UV_PYTHON_INSTALL_DIR:-$(dirname "$OM")/.uv-python}
  local venv=$OM/$1/.venv
  env -u VIRTUAL_ENV -u UV_PROJECT_ENVIRONMENT -u UV_NO_CONFIG uv sync --project "$OM/$1" --python 3.12 --frozen --no-dev "${@:3}"
  "$venv/bin/python" -c "$2"
}
sglang() {
  local args=(--extra playground)
  # An LMMS setup in an existing playground venv must retain its optional packages.
  ((LMMS)) && args=(--inexact)
  uv_env envs/sglang "import sglang, torch; print('sglang', sglang.__version__, 'torch', torch.__version__)" "${args[@]}"
  local python=$OM/envs/sglang/.venv/bin/python
  PYTHONPATH="$OM" "$python" -c 'from ora.rl.rollout.sglang_serving import validate_serving_runtime; validate_serving_runtime()'
  if ((!LMMS)); then PYTHONPATH="$OM:$OM/serving/sglang" "$python" -c 'import omni_yam.front'; fi
}
flashrt() {  # the environment (FLASHRT_PYTHON: that one instead), then the pinned FlashRT sources and the kernel library of this node's GPUs
  [ -n "${FLASHRT_PYTHON:-}" ] || uv_env envs/flashrt "import torch; print('torch', torch.__version__, 'CUDA', torch.version.cuda)"
  bash "$OM/envs/flashrt/install.sh"
}
yam() { uv_env envs/yam-hardware "import i2rt, mujoco; print('i2rt ok, mujoco', mujoco.__version__)"; }
voice() { uv_env envs/voice "import faster_whisper, kokoro; print('faster-whisper', faster_whisper.__version__, '+ kokoro')"; }

assets() {  # every package a scene loads; already-installed ones are skipped by prepare.py
  local py=$OM/envs/abc-sim/.venv/bin/python src=() dir=$ROOT/.cache/sim-assets u=${SIM_ASSETS_URI:-}
  case $u in
    "") ;;
    s3://*) aws s3 sync --only-show-errors "${u%/}/" "$dir/"; src=(--sim-source "$dir") ;;
    *) src=(--sim-source "$u") ;;
  esac
  cd "$OM" && PYTHONPATH=$OM "$py" -m ora.sim.abc.assets --all | sed 's/.*--sim-package //' | tr ' ' '\n' |
    xargs -P "${ASSET_JOBS:-8}" -I{} "$py" "$OM/ora/external/abc-rigor/prepare.py" --sim-package {} "${src[@]}"
  PYTHONPATH=$OM "$py" -m ora.sim.abc.assets --all --check | { ! grep MISSING; }
}

mjshare() {  # needs ora's venv (its MuJoCo headers + library)
  command -v gcc >/dev/null || fail "gcc missing (apt-get install -y gcc)"
  cd "$OM" && PYTHONPATH=$OM "$OM/envs/abc-sim/.venv/bin/python" -c "import sys; sys.path.insert(0, '$ROOT/ora/playground/stations')
import scene_cache; print(scene_cache._share()._name)"
}

install_uv() {
  command -v uv >/dev/null || { curl -fsSL https://astral.sh/uv/0.13.12/install.sh | sh; }
  command -v uv >/dev/null || fail "uv installation failed"
}
tools() {
  local need=() elevate=() commands=(gcc git) c
  ((EUID == 0)) || elevate=(sudo -n)
  ((LMMS)) || commands+=(tmux)
  ((!FLASHRT)) || commands+=(g++)
  for c in "${commands[@]}"; do command -v "$c" >/dev/null || need+=("$c"); done
  local libs; libs=$(ldconfig -p)
  if ((SIM || REAL)); then
    [[ $libs == *"libEGL.so.1 "* ]] || need+=(libegl1 libgl1 libopengl0)
    [[ $libs == *"libvulkan.so.1 "* ]] || need+=(libvulkan1)
  fi
  [[ $libs == *"libglib-2.0.so.0 "* ]] || need+=(libglib2.0-0)
  { command -v ffmpeg >/dev/null && [[ $libs == *"libavutil.so"* ]]; } || need+=(ffmpeg)
  ((${#need[@]} == 0)) || { "${elevate[@]}" apt-get update -qq && "${elevate[@]}" env DEBIAN_FRONTEND=noninteractive apt-get install -y -qq "${need[@]}"; }
  install_uv
  command -v uv "${commands[@]}"
}

fail() { echo "playground_setup: $*" >&2; exit 1; }
step() {  # step <name> <fn>: run in the background, log, remember the pid
  "$2" >"$LOGS/setup-$1.log" 2>&1 &
  PIDS+=($!) NAMES+=("$1"); echo "setup $1 ... (log $LOGS/setup-$1.log)"
}
PIDS=() NAMES=() SUB=()
(( !MOLMO || LMMS )) || fail "--molmoact2 requires --lmms"
(( !LMMS || !(REAL || VOICE || MODELS_ONLY || STATION_ONLY || SERVER_ONLY) )) || fail "--lmms needs an evaluation backend"
(( !STATION_ONLY || !(SERVER_ONLY || SGLANG || FLASHRT || MODELS_ONLY) )) || fail "--station-only cannot install a local model server"
(( !SERVER_ONLY || !(REAL || VOICE || MODELS_ONLY) )) || fail "--server-only installs a model server and its weights"
(( !LMMS || !FLASHRT )) || fail "--lmms and --flashrt are separate setups: the image evaluator runs on SGLang or vLLM, not on FlashRT"
if ((LMMS)); then PRECISION=${PRECISION-bf16}; fi
SHARED=()  # with --flashrt: the precisions another engine of this run installs too (their sources are that engine's)
if [[ -n $GIVEN_POLICY ]]; then
  # A policy the FlashRT server will be given says which pair it is. The launcher and the setup read it with the
  # same code (serving/flashrt/checkpoints.py): --precision, when given, has to be the policy's pair; without it the
  # pair is the policy's, not the card's default. The drafter to install is that pair's.
  ((FLASHRT && !SGLANG)) || fail "--given-policy names the policy of a FlashRT server: with --flashrt, and no other engine in the same setup"
  install_uv
  given=$(env -u UV_PROJECT_ENVIRONMENT -u VIRTUAL_ENV uv run --no-config --script "$ROOT/serving/flashrt/checkpoints.py" pair "policy=$GIVEN_POLICY") ||
    fail "the policy given to FlashRT is not one it serves (above)"
  [[ ! -v PRECISION || $PRECISION == "$given" ]] ||
    fail "the policy given to FlashRT ($GIVEN_POLICY) is the $given pair, not --precision $PRECISION"
  env -u UV_PROJECT_ENVIRONMENT -u VIRTUAL_ENV uv run --no-config --script "$ROOT/serving/flashrt/checkpoints.py" "$given" "policy=$GIVEN_POLICY" ||
    fail "the policy given to FlashRT cannot be served (above)"
  if [[ $given == fp8 ]] && caps=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2>/dev/null) && ! grep -qx '9\.0' <<<"$caps"; then
    fail "the policy given to FlashRT ($GIVEN_POLICY) is the fp8 pair, which this node's GPUs are not served with (the mixed pair)"
  fi
  PRECISION=$given
fi
if ((FLASHRT)) && [[ ! -v PRECISION ]] && ((!SKIP_MODELS && !(SKIP_POLICY && SKIP_DRAFTER))); then
  # Model downloads run alongside the Nexus checkout. Match the exact defaults in examples/ora_robot/targets.py.
  caps=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader) || fail "cannot identify GPUs; give --precision fp8 or mixed"
  precisions=()
  if grep -qx '9\.0' <<<"$caps"; then precisions+=(fp8); fi
  if grep -Eqx '(8|11|12)\.0' <<<"$caps"; then precisions+=(mixed); fi
  ((${#precisions[@]})) || fail "no supported FlashRT GPUs; give --precision fp8 or mixed for an offline install"
  FLASHRT_PRECISIONS=("${precisions[@]}")
  # next to another engine: also that engine's default pair (what it installs without --precision)
  if ((SGLANG)); then
    SHARED=(fp8)
    [[ " ${precisions[*]} " == *" fp8 "* ]] || precisions=(fp8 "${precisions[@]}")
  fi
else
  PRECISION=${PRECISION-fp8}
  [[ $PRECISION =~ ^(bf16|fp8|mixed)$ ]] || fail "--precision must be bf16, fp8 or mixed"
  if ((FLASHRT)) && [[ $PRECISION == bf16 ]]; then fail "FlashRT needs --precision fp8 or mixed"; fi
  precisions=("$PRECISION")
  FLASHRT_PRECISIONS=("$PRECISION")
  if ((SGLANG)); then SHARED=("$PRECISION"); fi
fi
SIM=$(( !LMMS && !REAL && !SERVER_ONLY ))
if ((!REAL && !FLASHRT && !STATION_ONLY && !MOLMO)); then SGLANG=1; fi
flashrt_caches() {  # what a cache already holds, in the foreground: the reason is on the terminal, nothing has started
  local precision own=0
  # The earlier combined repository is BF16, and a models directory holds one Hub snapshot: installing the releases
  # replaces it. So FlashRT cannot be installed next to an engine that uses it, nor into a directory that holds it.
  if [ -n "${PLAYGROUND_HF_REPO:-}" ] && ((SGLANG)); then
    fail "PLAYGROUND_HF_REPO names the earlier combined repository (BF16) for the other engine of this run; FlashRT serves the pinned pre-quantized releases and cannot share its models directory. $(own_directory)"
  fi
  if compgen -G "$MDIR/.current/*/one_model_config.json" >/dev/null; then
    fail "$MDIR holds the snapshot of the earlier combined repository (BF16), which installing FlashRT's releases would replace. $(own_directory)"
  fi
  for precision in "${FLASHRT_PRECISIONS[@]}"; do
    flashrt_pair "$precision" existing
    if flashrt_own "$precision"; then own=1; fi
  done
  if ((own)) && [ -n "${CHECKPOINT_URI:-}${DRAFTER_URI:-}${PLAYGROUND_HF_REPO:-}" ]; then
    echo "FlashRT: CHECKPOINT_URI, DRAFTER_URI and PLAYGROUND_HF_REPO are not used for its pair (the pinned pre-quantized releases)"
  fi
}
flashrt_node() {  # what the FlashRT step needs of this node, in the foreground, before anything is installed
  [ -z "${FLASHRT_PYTHON:-}" ] || [ -x "$FLASHRT_PYTHON" ] || fail "FLASHRT_PYTHON=$FLASHRT_PYTHON is not executable"
  bash "$OM/envs/flashrt/install.sh" --toolkit >/dev/null || exit 1
}
if ((MODELS_ONLY)); then
  (( ! SKIP_MODELS )) || fail "--models-only and --skip-models conflict"
  install_uv
  ((!FLASHRT)) || flashrt_caches
  models
  exit
fi
LOGS=$(mkdir -p "${AGENT_UI_LOGS:-$ROOT/logs}" && cd "${AGENT_UI_LOGS:-$ROOT/logs}" && pwd)
tools >"$LOGS/setup-tools.log" 2>&1 || { echo "  tools: FAILED ($LOGS/setup-tools.log)" >&2; exit 1; }  # gcc/git first
if ((SIM)); then
  [ -f "$OM/ora/external/abc-rigor/prepare.py" ] || git -C "$OM" submodule update --init ora/external/abc-rigor
  submodule=ora/external/abc-rigor
  [ "$(git -C "$OM/$submodule" rev-parse HEAD)" = "$(git -C "$OM" rev-parse "HEAD:$submodule")" ] ||
    fail "simulation needs the pinned abc-rigor revision. Check local changes, then run git submodule update $submodule."
fi
if ((SGLANG || FLASHRT)); then
  ((!FLASHRT)) || flashrt_node
  ((!FLASHRT || SKIP_MODELS)) || flashrt_caches
  ((SKIP_MODELS)) || step models models
fi
if ((SGLANG)); then
  if [ -z "${SGLANG_PYTHON:-}" ]; then step sglang sglang
  elif [ ! -x "$SGLANG_PYTHON" ]; then fail "SGLANG_PYTHON=$SGLANG_PYTHON is not executable"; fi
fi
((SIM)) && step ora ora
((LMMS)) && step lmms-eval lmms_eval
((MOLMO)) && step molmoact2 molmoact2
((FLASHRT)) && step flashrt flashrt
((REAL)) && step real yam
((VOICE)) && step voice voice
rc=0
for i in "${!PIDS[@]}"; do
  if wait "${PIDS[$i]}"; then echo "  ${NAMES[$i]}: ok"; else echo "  ${NAMES[$i]}: FAILED, see $LOGS/setup-${NAMES[$i]}.log" >&2; rc=1; fi
  if [ "${NAMES[$i]}" = ora ] && ((rc == 0)); then  # both need its venv; they run beside the other steps
    for f in assets mjshare; do
      ($f >"$LOGS/setup-$f.log" 2>&1 && echo "  $f: ok" || { echo "  $f: FAILED ($LOGS/setup-$f.log)" >&2; exit 1; }) &
      SUB+=($!)
    done
  fi
done
for p in ${SUB[@]+"${SUB[@]}"}; do wait "$p" || rc=1; done
if ((REAL && rc == 0)); then  # in the foreground: the operator picks the devices (prefilled from the last pick)
  echo "devices: pick the CAN adapter of each arm and the head / wrist cameras"
  (cd "$OM" && PYTHONPATH=$OM "$OM/envs/yam-hardware/.venv/bin/python" -m ora.robot.devices) ||
    { echo "  devices: not saved; again: PYTHONPATH=$OM $OM/envs/yam-hardware/.venv/bin/python -m ora.robot.devices" >&2; rc=1; }
fi
((rc == 0)) && echo "AGENT_UI_SETUP_DONE in $(($(date +%s) - t0)) s" || exit 1
