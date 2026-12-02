#!/usr/bin/env bash
set -euo pipefail
umask 077

tools_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
repo=$(cd -- "$tools_dir/../.." && pwd)
root=${INTERACTMV_ROOT:-$(dirname -- "$repo")}
upstream_revision=4277e0018232bac82bb2c103caf0893cedb711be

mode=${1:-status}
if (( $# )); then shift; fi
case "$mode" in
    status)
        printf 'Project directory %s\n' "$root"
        printf 'Source revision %s\n' "$(git -C "$repo" rev-parse --short HEAD)"
        df -h "$root"
        python3 --version
        if command -v expanse-client >/dev/null; then
            expanse-client user -r expanse -p
        fi
        ;;
    environment)
        python=${PYTHON_BIN:-python3}
        "$python" -c 'import sys; sys.exit(not ((3, 10) <= sys.version_info[:2] <= (3, 12)))'
        if [[ ! -e "$root/MV-Adapter" ]]; then
            git clone --no-checkout https://github.com/huanngzh/MV-Adapter.git "$root/MV-Adapter"
            git -C "$root/MV-Adapter" checkout --detach "$upstream_revision"
        fi
        test "$(git -C "$root/MV-Adapter" rev-parse --verify HEAD)" = "$upstream_revision"
        test -f "$root/MV-Adapter/mvadapter/pipelines/pipeline_mvadapter_i2mv_sdxl.py"
        if [[ ! -x "$root/venv/bin/python" ]]; then
            "$python" -m venv "$root/venv"
        fi
        python="$root/venv/bin/python"
        "$python" -m pip install --index-url https://download.pytorch.org/whl/cu124 torch==2.5.1 torchvision==0.20.1
        "$python" -m pip install -r "$repo/requirements-training.txt"
        PYTHONPATH="$repo/src" "$python" -B "$repo/setup/train.py" --help >/dev/null
        "$python" -c 'import torch; print("Torch", torch.__version__, "CUDA", torch.version.cuda)'
        ;;
    assets)
        "$root/venv/bin/python" -u "$tools_dir/stage_assets.py" "$root" "$@"
        ;;
    v100-check)
        "$root/venv/bin/python" - <<'PY'
import torch
assert torch.cuda.is_available(), 'Run the check in a GPU allocation'
for device in range(torch.cuda.device_count()):
    info = torch.cuda.get_device_properties(device)
    print(info.name, round(info.total_memory / 2**30, 2), 'GiB',
          torch.cuda.get_device_capability(device))
    x = torch.ones((1024, 1024), device=f'cuda:{device}', dtype=torch.float16)
    assert (x @ x)[0, 0].item() == 1024
print('FP16 CUDA check passed')
PY
        ;;
    *)
        printf '%s\n' 'Usage: bash prepare.sh [status|environment|assets|v100-check]' >&2
        exit 2
        ;;
esac
