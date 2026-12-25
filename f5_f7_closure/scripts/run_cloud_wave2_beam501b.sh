#!/usr/bin/env bash
set -euo pipefail

cd /workspace/cloud_f5_f7_kit

export HF_HOME=/workspace/hf_cache
export HF_XET_HIGH_PERFORMANCE=1
export HF_HUB_DOWNLOAD_TIMEOUT=300
export USE_HUB_KERNELS=0
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export TOKENIZERS_PARALLELISM=false
# keep HF_TOKEN and HF_XET_HIGH_PERFORMANCE

MODEL_ID="${MODEL_ID:-reflection/Beam-1.0-501B-A23B}"
TAG="${TAG:-beam_501b}"
QUANT="${QUANT:-bf16}"
ATTN_IMPL="${ATTN_IMPL:-sdpa}"
SOFTCAP="${SOFTCAP:-30.0}"
CHANNEL_MODE="${CHANNEL_MODE:-harmony}"
OUT_DIR="out_f5_f7"
OUT_JSON="${OUT_DIR}/f5_f7_${TAG}.json"
OUT_LOG="${OUT_DIR}/f5_f7_${TAG}_v31.log"

mkdir -p "${OUT_DIR}" "${HF_HOME}"

FREE_GB=$(df -BG /workspace | awk 'NR==2 {gsub(/G/,"",$4); print $4}')
echo "[PREFLIGHT] /workspace free=${FREE_GB}GB | GPUs=$(nvidia-smi -L | wc -l)"
if (( FREE_GB < 1250 )); then
  echo "[ABORT] Insufficient free disk space on /workspace (${FREE_GB}GB < 1250GB)."
  exit 1
fi

echo "[FETCH] Downloading ${MODEL_ID} into ${HF_HOME} (max_workers=16, Xet disabled)..."
python3 -u - "${MODEL_ID}" <<'PY'
import sys, time
from huggingface_hub import snapshot_download

mid = sys.argv[1]
t0 = time.perf_counter()
path = snapshot_download(
    repo_id=mid,
    max_workers=16,
    ignore_patterns=["*.msgpack", "*.h5", "original/*"],
)
print(f"[FETCH DONE] {mid} -> {path} ({time.perf_counter() - t0:.1f}s)", flush=True)
PY

echo "================================================================================"
echo "[START WAVE 2] ${TAG} | model=${MODEL_ID} | quant=${QUANT} | attn=${ATTN_IMPL} | softcap=${SOFTCAP}"
echo "================================================================================"
python3 -B -u ./run_cross_arch_f5_f7_closure.py \
  --model "${MODEL_ID}" \
  --quant "${QUANT}" \
  --attn-impl "${ATTN_IMPL}" \
  --softcap "${SOFTCAP}" \
  --channel-mode "${CHANNEL_MODE}" \
  --local-only \
  --out "${OUT_JSON}" 2>&1 | tee "${OUT_LOG}"

echo "[LEDGER] Rebuilding complete 7-model cross-architecture master ledger..."
python3 -B ./build_f5_f7_cross_arch_ledger.py --in-dir "${OUT_DIR}" --out-dir "${OUT_DIR}"

diff -u $(python3 -c "import transformers.integrations.moe as m; print(m.__file__ + '.bak', m.__file__)") \
  > "${OUT_DIR}/transformers_moe_py28.diff" || true

{
  date -u
  nvidia-smi --query-gpu=index,name,driver_version,memory.total --format=csv
  python3 --version
  python3 -c "import torch, transformers, bitsandbytes, huggingface_hub; print('torch', torch.__version__, 'cuda', torch.version.cuda, 'transformers', transformers.__version__, 'bnb', bitsandbytes.__version__, 'hf_hub', huggingface_hub.__version__)"
} > "${OUT_DIR}/env_manifest_wave2.txt"

sha256sum \
  run_cross_arch_f5_f7_closure.py \
  build_f5_f7_cross_arch_ledger.py \
  "${OUT_DIR}"/f5_f7_*.json \
  "${OUT_DIR}/f5_f7_master_ledger.md" \
  "${OUT_DIR}/harness_v3_to_v31.diff" \
  "${OUT_DIR}/transformers_moe_py28.diff" \
  "${OUT_DIR}/env_manifest.txt" \
  "${OUT_DIR}/env_manifest_wave2.txt" \
  > "${OUT_DIR}/SHA256SUMS_wave2.txt"

tar -czvf /workspace/wave2_f5_f7_complete_7model_bundle.tar.gz \
  --exclude='__pycache__' \
  run_cross_arch_f5_f7_closure.py \
  run_cross_arch_f5_f7_closure.v3_orig.py \
  build_f5_f7_cross_arch_ledger.py \
  run_cloud_wave1*.sh \
  run_cloud_wave2_beam501b.sh \
  "${OUT_DIR}"

echo "[WAVE 2 COMPLETE] Pull /workspace/wave2_f5_f7_complete_7model_bundle.tar.gz before terminating pod!"
ls -lh /workspace/wave2_f5_f7_complete_7model_bundle.tar.gz
