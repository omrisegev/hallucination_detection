#!/bin/bash
# RC_RUNBOOK section 2 (login node): snapshot the readers into $S/hf_cache/hub at pinned revisions; writes $W/MODELS.json.
# Revisions = HF commits read on 2026-12-20. The 3 Llama readers come from ungated mirrors whose every model file
# (weights, config, tokenizer, generation config) equals meta-llama main by sha256 / git blob id (LLAMA_MIRRORS.json).
# Idempotent: an existing snapshot of the same revision is kept.
#   bash fetch_models.sh [hub_id ...]      (default: every reader)
set -uo pipefail
RTQ_PKG=$(cd "$(dirname "$0")/.." && pwd)
source $RTQ_PKG/aircc/common_rtq.sh
declare -A REV=(
  [Qwen/Qwen2.5-1.5B-Instruct]=989aa7980e4cf806f80c7fef2b1adb7bc71aa306
  [Qwen/Qwen2.5-3B-Instruct]=aa8e72537993ba99e69dfaafa59ed015b17504d1
  [Qwen/Qwen2.5-7B-Instruct]=a09a35458c702b33eeacc393d103063234e8bc28
  [alpindale/Llama-3.2-1B-Instruct]=f92201d8185818a9d079b3b52efdab4b68bdd17f
  [alpindale/Llama-3.2-3B-Instruct]=7329e41abc8494570aead2c3d0ebb006f41c64bc
  [RedHatAI/Llama-3.1-8B-Instruct]=83c927477af31b2c66de4c0210ae5fa04b28289b
  [microsoft/Phi-4-mini-instruct]=cfbefacb99257ffa30c83adab238a50856ac3083
  [Qwen/Qwen2.5-Math-7B-Instruct]=ef9926d75ab1d54532f6a30dd5e760355eb9aa4d
)
ids=${*:-${!REV[@]}}
mkdir -p $W
for m in $ids; do
  echo "[fetch] $m ${REV[$m]}"
  PYTHONPATH=$S/pylib_login_dl python3 - "$m" "${REV[$m]}" "$H" <<'EOF' || echo "[fetch] FAILED $m"
import sys
from huggingface_hub import snapshot_download
m, rev, cache = sys.argv[1:4]
p = snapshot_download(m, revision=rev, cache_dir=cache,
                      allow_patterns=['*.json', '*.safetensors', '*.model', '*.tiktoken', '*.jinja', '*.py', 'merges.txt', 'vocab*'])
print('[fetch] ok', p)
EOF
done
PYTHONPATH=$S/pylib_login_dl python3 - "$H" "$W/MODELS.json" <<'EOF'
import json, os, sys, hashlib
H, out = sys.argv[1:3]; R = {}
for d in sorted(os.listdir(H)):
    if not d.startswith('models--'): continue
    snaps = os.listdir(os.path.join(H, d, 'snapshots')) if os.path.isdir(os.path.join(H, d, 'snapshots')) else []
    tj = [os.path.join(H, d, 'snapshots', s, 'tokenizer.json') for s in snaps]
    R[d[8:].replace('--', '/', 1)] = dict(snapshots=snaps, tokenizer_sha256=[hashlib.sha256(open(t, 'rb').read()).hexdigest()
                                                                            if os.path.exists(t) else None for t in tj])
json.dump(R, open(out, 'w'), indent=1); print(json.dumps(R, indent=1))
EOF
