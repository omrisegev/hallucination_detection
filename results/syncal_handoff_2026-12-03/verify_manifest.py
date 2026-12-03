"""Check files against a `shasum -a 256` manifest (works on Windows, macOS and Linux).

Usage, from the repository root:
    python results/syncal_handoff_2026-12-03/verify_manifest.py results/syncal_handoff_2026-12-03/MANIFEST_SHA256.txt
Exits 1 if any file is missing or differs.
"""
import hashlib
import sys
from pathlib import Path


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def main(manifest):
    bad = 0
    lines = [l for l in Path(manifest).read_text(encoding='utf-8').splitlines() if l.strip()]
    for line in lines:
        digest, name = line.split(None, 1)
        name = name.lstrip('*')
        p = Path(name)
        if not p.is_file():
            print(f'MISSING  {name}')
            bad += 1
        elif sha256(p) != digest:
            print(f'DIFFERS  {name}')
            bad += 1
    print(f'{len(lines) - bad} of {len(lines)} files OK')
    return 1 if bad else 0


if __name__ == '__main__':
    sys.exit(main(sys.argv[1]))
