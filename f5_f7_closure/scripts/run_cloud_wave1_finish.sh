#!/usr/bin/env bash
set -euo pipefail

OUT_DIR="${OUT_DIR:-./out_f5_f7}"
PY="${PY:-python3}"
SCRIPT="./run_cross_arch_f5_f7_closure.py"
mkdir -p "${OUT_DIR}"

run_one() {
  local tag="$1"
  local model="$2"
  shift 2
  local out_file="${OUT_DIR}/f5_f7_${tag}.json"
  local log_file="${OUT_DIR}/f5_f7_${tag}.log"

  if [[ -f "${out_file}" ]]; then
    echo "[SKIP] ${tag} already exists -> ${out_file}"
    return 0
  fi

  echo "================================================================================"
  echo "[START] ${tag} | model=${model} | flags=$*"
  echo "================================================================================"
  ${PY} -B -u "${SCRIPT}" --model "${model}" "$@" --check-template-only | tee "${log_file}"
  ${PY} -B -u "${SCRIPT}" --model "${model}" "$@" --out "${out_file}" 2>&1 | tee -a "${log_file}"
}

# [DONE] run_one "qwen25_7b"   "Qwen/Qwen2.5-7B-Instruct"         --quant bf16 --run-f6-quant
# [DONE] run_one "llama31_8b"  "unsloth/Llama-3.1-8B-Instruct" --quant bf16 --run-f6-quant
# [DONE] run_one "gemma3_12b"  "unsloth/gemma-3-12b-it"            --quant bf16 --run-f6-quant
# [DONE] run_one "gemma4_12b"  "unsloth/gemma-4-12b-it"            --quant bf16 --run-f6-quant --channel-mode gemma4
run_one "gpt_oss_20b" "openai/gpt-oss-20b"               --quant bf16 --channel-mode harmony --attn-impl eager

if [[ -n "${MUSE_CHANNEL_PREFIX:-}" ]]; then
  run_one "muse_glimmer_30b" "meta-models/Muse-Glimmer-1.5-30B" --quant bf16 --softcap 20.0 --run-f6-quant --channel-prefix "${MUSE_CHANNEL_PREFIX}"
else
  run_one "muse_glimmer_30b" "meta-models/Muse-Glimmer-1.5-30B" --quant bf16 --softcap 20.0 --run-f6-quant --channel-mode muse_user
fi

echo "[WAVE 1 COMPLETE] Building cross-architecture ledger..."
${PY} -B ./build_f5_f7_cross_arch_ledger.py --in-dir "${OUT_DIR}" --out-dir "${OUT_DIR}"
