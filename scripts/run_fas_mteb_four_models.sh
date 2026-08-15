#!/usr/bin/env bash
# Evaluate all four BitNet/Harrier embedding models on the Persian fas MTEB suite
# (mteb-customized parity: same 10 tasks, languages=fas).
#
# Models:
#   - microsoft/harrier-oss-v1-0.6b   (teacher, HF/GPU)
#   - microsoft/harrier-oss-v1-270m   (teacher, HF/GPU)
#   - microsoft/bitnet-embedding-0.6b (student, GGUF/CPU)
#   - microsoft/bitnet-embedding-270m (student, GGUF/CPU)
#
# Example:
#   ./scripts/run_fas_mteb_four_models.sh --device cuda:0 --threads 8
#   ./scripts/run_fas_mteb_four_models.sh --only 0.6b-student --threads 16
#
# Skip missing student GGUFs with --skip-missing, or download first via
# scripts/run_embedding_mteb_benchmark.sh --pair {0.6b|270m} --download ...
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DEVICE="${DEVICE:-cuda:0}"
BATCH_SIZE=64
STUDENT_BATCH_SIZE=256
THREADS=8
MODELS_DIR="${ROOT}/models"
OUTPUT_ROOT="${ROOT}/eval_results"
BUILD_DIR="${ROOT}/build"
# Shared dataset cache (avoids re-downloading MTEB/fas corpora).
export HF_HOME="${HF_HOME:-/home/farnaz.babalou/hf_cache}"
PYTHON_BIN="${PYTHON_BIN:-/home/shared/miniconda3/envs/bitembed/bin/python}"
SKIP_MISSING=0
OVERWRITE=0
ONLY=""  # empty | teachers | students | 0.6b | 270m | {0.6b|270m}-{teacher|student}

usage() {
  cat <<EOF
Usage: $(basename "$0") [options]

Runs --tasks fas --languages fas for the four canonical teacher/student models.

Options:
  --device DEVICE         Teacher HF device (default: cuda:0)
  --batch-size N          Teacher HF batch size (default: 64)
  --student-batch-size N  Student GGUF text batch size (default: 256)
  --threads N             Student GGUF CPU threads (default: 8)
  --models-dir DIR        Local models root (default: ./models)
  --output-root DIR       Results root (default: ./eval_results)
  --build-dir DIR         BitNet build dir with llama-embedding
  --python PATH           Python interpreter (default: bitembed conda env)
  --hf-home DIR           Override HF_HOME (default: /home/farnaz.babalou/hf_cache)
  --only SELECTOR         Run a subset of the four models:
                            teachers | students | 0.6b | 270m
                            0.6b-teacher | 0.6b-student
                            270m-teacher | 270m-student
                          Reversed aliases (teacher-0.6b, student-270m, …) also work.
  --skip-missing          Skip student runs when GGUF is absent
  --overwrite             Recompute MTEB tasks even if cached
  -h, --help              Show help

Environment:
  HF_HOME                 Defaults to /home/farnaz.babalou/hf_cache inside this script
  CUDA_VISIBLE_DEVICES    Optional GPU selection for teachers
  TOKENIZERS_PARALLELISM  Defaults to false if unset
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --device) DEVICE="$2"; shift 2 ;;
    --batch-size) BATCH_SIZE="$2"; shift 2 ;;
    --student-batch-size) STUDENT_BATCH_SIZE="$2"; shift 2 ;;
    --threads) THREADS="$2"; shift 2 ;;
    --models-dir) MODELS_DIR="$2"; shift 2 ;;
    --output-root) OUTPUT_ROOT="$2"; shift 2 ;;
    --build-dir) BUILD_DIR="$2"; shift 2 ;;
    --python) PYTHON_BIN="$2"; shift 2 ;;
    --hf-home) export HF_HOME="$2"; shift 2 ;;
    --only) ONLY="$2"; shift 2 ;;
    --skip-missing) SKIP_MISSING=1; shift ;;
    --overwrite) OVERWRITE=1; shift ;;
    -h|--help) usage; exit 0 ;;
    *) echo "Unknown arg: $1" >&2; usage; exit 1 ;;
  esac
done

export TOKENIZERS_PARALLELISM="${TOKENIZERS_PARALLELISM:-false}"

if [[ ! -x "${PYTHON_BIN}" ]] && ! command -v "${PYTHON_BIN}" >/dev/null 2>&1; then
  echo "Python not found: ${PYTHON_BIN}" >&2
  exit 1
fi

mkdir -p "${OUTPUT_ROOT}"
OVERWRITE_ARGS=()
if [[ "${OVERWRITE}" -eq 1 ]]; then
  OVERWRITE_ARGS+=(--overwrite)
fi

run_teacher() {
  local model_id="$1"
  local tag="$2"
  local out="${OUTPUT_ROOT}/fas_teacher_${tag}"
  echo "=== Teacher ${model_id} -> ${out} ==="
  "${PYTHON_BIN}" "${ROOT}/utils/eval_mteb_embeddings.py" \
    --model "${model_id}" \
    --backend hf \
    --role teacher \
    --device "${DEVICE}" \
    --batch-size "${BATCH_SIZE}" \
    --tasks fas \
    --languages fas \
    --output-dir "${out}" \
    "${OVERWRITE_ARGS[@]}"
}

run_student() {
  local model_id="$1"
  local tag="$2"
  local gguf_name="$3"
  local gguf="${MODELS_DIR}/${model_id##*/}/${gguf_name}"
  local out="${OUTPUT_ROOT}/fas_student_${tag}"
  if [[ ! -f "${gguf}" ]]; then
    if [[ "${SKIP_MISSING}" -eq 1 ]]; then
      echo "=== SKIP student ${model_id}: missing GGUF ${gguf} ==="
      return 0
    fi
    echo "Missing student GGUF: ${gguf}" >&2
    echo "Download with: ./scripts/run_embedding_mteb_benchmark.sh --pair ${tag} --download --stage quality --quick ..." >&2
    exit 1
  fi
  echo "=== Student ${model_id} -> ${out} ==="
  "${PYTHON_BIN}" "${ROOT}/utils/eval_mteb_embeddings.py" \
    --model "${model_id}" \
    --backend gguf \
    --role student \
    --gguf "${gguf}" \
    --build-dir "${BUILD_DIR}" \
    --threads "${THREADS}" \
    --batch-size "${STUDENT_BATCH_SIZE}" \
    --pooling last \
    --tasks fas \
    --languages fas \
    --output-dir "${out}" \
    "${OVERWRITE_ARGS[@]}"
}

want_teachers=0
want_students=0
want_06=0
want_270=0
case "${ONLY}" in
  "")
    want_teachers=1; want_students=1; want_06=1; want_270=1
    ;;
  teachers)
    want_teachers=1; want_06=1; want_270=1
    ;;
  students)
    want_students=1; want_06=1; want_270=1
    ;;
  0.6b)
    want_teachers=1; want_students=1; want_06=1
    ;;
  270m)
    want_teachers=1; want_students=1; want_270=1
    ;;
  0.6b-teacher|teacher-0.6b)
    want_teachers=1; want_06=1
    ;;
  0.6b-student|student-0.6b)
    want_students=1; want_06=1
    ;;
  270m-teacher|teacher-270m)
    want_teachers=1; want_270=1
    ;;
  270m-student|student-270m)
    want_students=1; want_270=1
    ;;
  *)
    echo "Unsupported --only: ${ONLY}" >&2
    echo "Use: teachers | students | 0.6b | 270m | 0.6b-teacher | 0.6b-student | 270m-teacher | 270m-student" >&2
    exit 1
    ;;
esac

echo "HF_HOME=${HF_HOME}"
echo "Python=${PYTHON_BIN}"
echo "Output root=${OUTPUT_ROOT}"
echo "Only=${ONLY:-all}"
echo "Teacher batch-size=${BATCH_SIZE}  Student batch-size=${STUDENT_BATCH_SIZE}  Threads=${THREADS}"

if [[ "${want_teachers}" -eq 1 && "${want_06}" -eq 1 ]]; then
  run_teacher "microsoft/harrier-oss-v1-0.6b" "0.6b"
fi
if [[ "${want_teachers}" -eq 1 && "${want_270}" -eq 1 ]]; then
  run_teacher "microsoft/harrier-oss-v1-270m" "270m"
fi
if [[ "${want_students}" -eq 1 && "${want_06}" -eq 1 ]]; then
  run_student "microsoft/bitnet-embedding-0.6b" "0.6b" "bitnet-embeddings-0.6b-bf16-i2_s.gguf"
fi
if [[ "${want_students}" -eq 1 && "${want_270}" -eq 1 ]]; then
  run_student "microsoft/bitnet-embedding-270m" "270m" "bitnet-embeddings-270m-bf16-i2_s.gguf"
fi

echo "Done. Results under ${OUTPUT_ROOT}/fas_{teacher,student}_{0.6b,270m}"
