#!/usr/bin/env bash
# Reproduce teacher/student MTEB quality + timing and controlled CPU throughput.
#
# Example (quality only, quick subset, teacher 0.6B on GPU):
#   ./scripts/run_embedding_mteb_benchmark.sh \
#     --pair 0.6b --stage quality --quick \
#     --device cuda:0 --models-dir ./models --output-root ./eval_results
#
# Example (speed only, after GGUFs exist):
#   ./scripts/run_embedding_mteb_benchmark.sh \
#     --pair 0.6b --stage speed \
#     --teacher-gguf ./models/harrier-0.6b-f16.gguf \
#     --student-gguf ./models/bitnet-0.6b-i2_s.gguf \
#     --output-root ./eval_results
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PAIR="0.6b"
STAGE="all"          # quality|speed|all
QUICK=0
DEVICE="cpu"
BATCH_SIZE=32
THREADS=8
MODELS_DIR="${ROOT}/models"
OUTPUT_ROOT="${ROOT}/eval_results"
BUILD_DIR="${ROOT}/build"
PROMPTS="${ROOT}/assets/mteb_v2_eval_prompts.json"
BENCHMARK="MTEB(Multilingual, v2)"
TEACHER_GGUF=""
STUDENT_GGUF=""
TEACHER_HF=""
STUDENT_HF=""
DOWNLOAD=0
CONVERT=0
OVERWRITE=0
DTYPE=""
TEACHER_REVISION=""
STUDENT_REVISION=""
RUN_DIR_OVERRIDE=""
PYTHON_BIN="${PYTHON_BIN:-python3}"

usage() {
  sed -n '1,20p' "$0"
  cat <<EOF

Options:
  --pair {0.6b|270m}           Model size pair (default: 0.6b)
  --stage {quality|speed|all}  What to run (default: all)
  --quick                      Use small verification task subset
  --benchmark NAME             Named MTEB benchmark (default: MTEB(Multilingual, v2))
  --device DEVICE              HF device, e.g. cpu or cuda:0
  --batch-size N               HF encode batch size
  --threads N                  CPU threads for GGUF / llama-bench
  --models-dir DIR             HF download / local model root
  --output-root DIR            Results root (timestamped subdir created)
  --run-dir DIR                Reuse an existing/new run dir (enables resume)
  --build-dir DIR              CMake build dir containing llama-* binaries
  --teacher-gguf PATH          Teacher F16 GGUF
  --student-gguf PATH          Student I2_S GGUF
  --teacher-hf PATH            Local teacher HF dir (optional)
  --student-hf PATH            Local student HF safetensors dir (optional/private)
  --download                   hf download teacher HF + student GGUF
  --convert                    Convert local HF dirs to GGUF before speed stage
  --overwrite                  Recompute MTEB tasks even if cached
  --dtype DTYPE                HF torch dtype (bfloat16|float16|float32)
  --teacher-revision COMMIT    Immutable teacher HF model revision
  --student-revision COMMIT    Immutable student HF model revision
  --python PATH                Python interpreter (default: python3 / \$PYTHON_BIN)
  -h, --help                   Show help
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --pair) PAIR="$2"; shift 2 ;;
    --stage) STAGE="$2"; shift 2 ;;
    --quick) QUICK=1; shift ;;
    --benchmark) BENCHMARK="$2"; shift 2 ;;
    --device) DEVICE="$2"; shift 2 ;;
    --batch-size) BATCH_SIZE="$2"; shift 2 ;;
    --threads) THREADS="$2"; shift 2 ;;
    --models-dir) MODELS_DIR="$2"; shift 2 ;;
    --output-root) OUTPUT_ROOT="$2"; shift 2 ;;
    --run-dir) RUN_DIR_OVERRIDE="$2"; shift 2 ;;
    --build-dir) BUILD_DIR="$2"; shift 2 ;;
    --teacher-gguf) TEACHER_GGUF="$2"; shift 2 ;;
    --student-gguf) STUDENT_GGUF="$2"; shift 2 ;;
    --teacher-hf) TEACHER_HF="$2"; shift 2 ;;
    --student-hf) STUDENT_HF="$2"; shift 2 ;;
    --download) DOWNLOAD=1; shift ;;
    --convert) CONVERT=1; shift ;;
    --overwrite) OVERWRITE=1; shift ;;
    --dtype) DTYPE="$2"; shift 2 ;;
    --teacher-revision) TEACHER_REVISION="$2"; shift 2 ;;
    --student-revision) STUDENT_REVISION="$2"; shift 2 ;;
    --python) PYTHON_BIN="$2"; shift 2 ;;
    -h|--help) usage; exit 0 ;;
    *) echo "Unknown arg: $1" >&2; usage; exit 1 ;;
  esac
done

case "$PAIR" in
  0.6b)
    TEACHER_ID="microsoft/harrier-oss-v1-0.6b"
    STUDENT_ID="microsoft/bitnet-embedding-0.6b"
    STUDENT_GGUF_NAME="bitnet-embeddings-0.6b-bf16-i2_s.gguf"
    ;;
  270m)
    TEACHER_ID="microsoft/harrier-oss-v1-270m"
    STUDENT_ID="microsoft/bitnet-embedding-270m"
    STUDENT_GGUF_NAME="bitnet-embeddings-270m-bf16-i2_s.gguf"
    ;;
  *)
    echo "Unsupported --pair: $PAIR" >&2
    exit 1
    ;;
esac

if [[ -n "$RUN_DIR_OVERRIDE" ]]; then
  RUN_DIR="$RUN_DIR_OVERRIDE"
else
  TIMESTAMP="$(date -u +%Y%m%dT%H%M%SZ)"
  RUN_DIR="${OUTPUT_ROOT}/${PAIR}_${TIMESTAMP}"
fi
mkdir -p "$RUN_DIR" "$MODELS_DIR"
echo "Run directory: $RUN_DIR"

fail() { echo "ERROR: $*" >&2; exit 1; }

need_cmd() {
  command -v "$1" >/dev/null 2>&1 || fail "Missing command: $1"
}

check_python_deps() {
  "$PYTHON_BIN" - <<'PY' || fail "Install eval deps: pip install -r requirements-eval.txt"
import mteb, sentence_transformers, torch, pandas, numpy
print("mteb", mteb.__version__)
print("sentence_transformers", sentence_transformers.__version__)
print("torch", torch.__version__)
PY
}

download_artifacts() {
  need_cmd hf
  local teacher_dir="${TEACHER_HF:-${MODELS_DIR}/${TEACHER_ID##*/}}"
  local student_dir="${MODELS_DIR}/${STUDENT_ID##*/}"
  mkdir -p "$teacher_dir" "$student_dir"
  echo "Downloading teacher HF: $TEACHER_ID -> $teacher_dir"
  hf download "$TEACHER_ID" --local-dir "$teacher_dir"
  TEACHER_HF="$teacher_dir"
  echo "Downloading student GGUF: $STUDENT_ID/$STUDENT_GGUF_NAME"
  hf download "$STUDENT_ID" "$STUDENT_GGUF_NAME" --local-dir "$student_dir"
  STUDENT_GGUF="${STUDENT_GGUF:-${student_dir}/${STUDENT_GGUF_NAME}}"
}

resolve_defaults() {
  TEACHER_HF="${TEACHER_HF:-${MODELS_DIR}/${TEACHER_ID##*/}}"
  if [[ -z "$STUDENT_GGUF" ]]; then
    local cand="${MODELS_DIR}/${STUDENT_ID##*/}/${STUDENT_GGUF_NAME}"
    if [[ -f "$cand" ]]; then
      STUDENT_GGUF="$cand"
    fi
  fi
  if [[ -z "$TEACHER_GGUF" ]]; then
    local cand="${MODELS_DIR}/${TEACHER_ID##*/}-f16.gguf"
    if [[ -f "$cand" ]]; then
      TEACHER_GGUF="$cand"
    fi
  fi
}

run_quality() {
  check_python_deps
  [[ -f "$PROMPTS" ]] || fail "Missing prompts file: $PROMPTS"

  local common_args=(
    --prompts "$PROMPTS"
    --benchmark "$BENCHMARK"
    --batch-size "$BATCH_SIZE"
  )
  local teacher_revision_args=()
  local student_revision_args=()
  if [[ -n "$TEACHER_REVISION" ]]; then
    teacher_revision_args+=(--revision "$TEACHER_REVISION")
  fi
  if [[ -n "$STUDENT_REVISION" ]]; then
    student_revision_args+=(--revision "$STUDENT_REVISION")
  fi
  if [[ "$QUICK" -eq 1 ]]; then
    common_args+=(--quick)
  fi
  if [[ "$OVERWRITE" -eq 1 ]]; then
    common_args+=(--overwrite)
  fi
  if [[ -n "$DTYPE" ]]; then
    common_args+=(--dtype "$DTYPE")
  fi

  # Teacher: public HF safetensors via SentenceTransformers
  local teacher_out="${RUN_DIR}/quality_teacher"
  mkdir -p "$teacher_out"
  if [[ -d "$TEACHER_HF" ]]; then
    echo "Quality: teacher local HF dir $TEACHER_HF"
    "$PYTHON_BIN" "$ROOT/utils/eval_mteb_embeddings.py" \
      --model "$TEACHER_HF" \
      --backend local-hf \
      --role teacher \
      --device "$DEVICE" \
      --output-dir "$teacher_out" \
      "${teacher_revision_args[@]}" \
      "${common_args[@]}"
  else
    echo "Quality: teacher HF hub id $TEACHER_ID"
    "$PYTHON_BIN" "$ROOT/utils/eval_mteb_embeddings.py" \
      --model "$TEACHER_ID" \
      --backend hf \
      --role teacher \
      --device "$DEVICE" \
      --output-dir "$teacher_out" \
      "${teacher_revision_args[@]}" \
      "${common_args[@]}"
  fi

  # Student: prefer private/local safetensors if provided; else public GGUF
  local student_out="${RUN_DIR}/quality_student"
  mkdir -p "$student_out"
  if [[ -n "$STUDENT_HF" && -d "$STUDENT_HF" && -f "$STUDENT_HF/config.json" ]]; then
    echo "Quality: student local HF safetensors $STUDENT_HF"
    "$PYTHON_BIN" "$ROOT/utils/eval_mteb_embeddings.py" \
      --model "$STUDENT_HF" \
      --backend local-hf \
      --role student \
      --device "$DEVICE" \
      --output-dir "$student_out" \
      "${student_revision_args[@]}" \
      "${common_args[@]}"
  else
    [[ -n "$STUDENT_GGUF" && -f "$STUDENT_GGUF" ]] || fail \
      "Student GGUF required for public BitNet quality eval. Pass --student-gguf or --download."
    [[ -d "$BUILD_DIR" ]] || fail "Build dir not found: $BUILD_DIR"
    [[ -x "$BUILD_DIR/bin/llama-embedding" || -f "$BUILD_DIR/bin/llama-embedding" ]] || fail \
      "llama-embedding missing under $BUILD_DIR/bin. Build the embedding branch first."
    echo "Quality: student GGUF $STUDENT_GGUF (public BitNet weights are GGUF-only)"
    "$PYTHON_BIN" "$ROOT/utils/eval_mteb_embeddings.py" \
      --model "$STUDENT_ID" \
      --backend gguf \
      --role student \
      --gguf "$STUDENT_GGUF" \
      --build-dir "$BUILD_DIR" \
      --threads "$THREADS" \
      --output-dir "$student_out" \
      "${common_args[@]}"
  fi

  "$PYTHON_BIN" "$ROOT/utils/report_embedding_mteb.py" \
    --run-dir "$RUN_DIR" \
    --pair "$PAIR"
}

run_speed() {
  [[ -d "$BUILD_DIR" ]] || fail "Build dir not found: $BUILD_DIR"
  [[ -x "$BUILD_DIR/bin/llama-bench" || -f "$BUILD_DIR/bin/llama-bench" ]] || fail \
    "llama-bench missing under $BUILD_DIR/bin"

  local speed_args=(
    --pair "$PAIR"
    --build-dir "$BUILD_DIR"
    --threads "$THREADS"
    --output-dir "${RUN_DIR}/speed"
  )

  if [[ "$CONVERT" -eq 1 ]]; then
    [[ -n "$TEACHER_HF" && -d "$TEACHER_HF" ]] || fail "--convert needs --teacher-hf"
    [[ -n "$STUDENT_HF" && -d "$STUDENT_HF" ]] || fail \
      "--convert needs a local BitNet safetensors dir via --student-hf"
    TEACHER_GGUF="${TEACHER_GGUF:-${MODELS_DIR}/${TEACHER_ID##*/}-f16.gguf}"
    STUDENT_GGUF="${STUDENT_GGUF:-${MODELS_DIR}/${STUDENT_ID##*/}/${STUDENT_GGUF_NAME}}"
    speed_args+=(--convert --teacher-hf-dir "$TEACHER_HF" --student-hf-dir "$STUDENT_HF")
    if [[ "$OVERWRITE" -eq 1 ]]; then
      speed_args+=(--overwrite-gguf)
    fi
  fi

  if [[ "$CONVERT" -eq 0 ]]; then
    [[ -n "$TEACHER_GGUF" && -f "$TEACHER_GGUF" ]] || fail "Missing --teacher-gguf (F16 Harrier)"
    [[ -n "$STUDENT_GGUF" && -f "$STUDENT_GGUF" ]] || fail "Missing --student-gguf (I2_S BitNet)"
  fi

  "$PYTHON_BIN" "$ROOT/utils/benchmark_embedding_speed.py" \
    --teacher-gguf "$TEACHER_GGUF" \
    --student-gguf "$STUDENT_GGUF" \
    "${speed_args[@]}"

  "$PYTHON_BIN" "$ROOT/utils/report_embedding_mteb.py" \
    --run-dir "$RUN_DIR" \
    --pair "$PAIR"
}

# ---- main ----
need_cmd "$PYTHON_BIN"
resolve_defaults
if [[ "$DOWNLOAD" -eq 1 ]]; then
  download_artifacts
  resolve_defaults
fi

case "$STAGE" in
  quality) run_quality ;;
  speed) run_speed ;;
  all)
    run_quality
    run_speed
    ;;
  *) fail "Unknown --stage: $STAGE" ;;
esac

echo "Done. Results in: $RUN_DIR"
