#!/usr/bin/env bash
set -euo pipefail

KIT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${KIT_DIR}"

echo "=========================================================================="
echo "  TritonCryoEM v0.1.0 — Linux / WSL2 显卡跨平台科研算子一键测速包"
echo "=========================================================================="

check_py() {
    local py="$1"
    [ -x "$(command -v "$py" 2>/dev/null || echo "$py")" ] || return 1
    "$py" - <<'PY' >/dev/null 2>&1
import torch, triton, triton.language as tl
assert torch.cuda.is_available()
@triton.jit
def _k(p):
    tl.store(p, tl.load(p) + 1.0)
x = torch.zeros(1, device="cuda", dtype=torch.float32)
_k[(1,)](x)
torch.cuda.synchronize()
assert float(x.item()) == 1.0
PY
}

SELECTED_PY=""
if [ -x "${KIT_DIR}/.bench_venv/bin/python" ] && check_py "${KIT_DIR}/.bench_venv/bin/python"; then
    SELECTED_PY="${KIT_DIR}/.bench_venv/bin/python"
    echo "[环境] 复用本地独立测试环境 .bench_venv"
elif check_py "python3"; then
    SELECTED_PY="python3"
    echo "[环境] 检测到现有可用 PyTorch+Triton GPU 环境 (python3)，零下载直接开跑！"
elif check_py "python"; then
    SELECTED_PY="python"
    echo "[环境] 检测到现有可用 PyTorch+Triton GPU 环境 (python)，零下载直接开跑！"
else
    echo "[环境] 正在当前文件夹内创建独立隔离虚拟环境 (.bench_venv，支持 RTX 40/50 系 cu128，不污染系统环境)..."
    python3 -m venv "${KIT_DIR}/.bench_venv"
    "${KIT_DIR}/.bench_venv/bin/python" -m pip install -q -U pip
    "${KIT_DIR}/.bench_venv/bin/python" -m pip install numpy -i https://pypi.tuna.tsinghua.edu.cn/simple --extra-index-url https://pypi.org/simple
    "${KIT_DIR}/.bench_venv/bin/python" -m pip install torch triton --index-url https://download.pytorch.org/whl/cu128
    SELECTED_PY="${KIT_DIR}/.bench_venv/bin/python"
fi

"${SELECTED_PY}" "${KIT_DIR}/run_friend_benchmark.py" "$@"
