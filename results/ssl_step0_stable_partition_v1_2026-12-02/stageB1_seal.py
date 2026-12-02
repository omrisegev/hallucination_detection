"""Stage B1 seal: write FREEZE.json once both benchmarks' arms and stability refits are frozen. DEV SIDE ONLY.
Reads only this folder's frozen outputs and hashes the code and inputs (hashing a file's bytes loads no array).

Usage:  .venv/bin/python -B stageB1_seal.py
"""
import json
import platform
import sys

import numpy as np

import lib

P, G, Pos, A = lib.P, lib.G, lib.Pos, lib.A


def main():
    here = lib.HERE
    code = sorted(here.glob('*.py')) + [here / 'PROTOCOL.md']
    modules = {name: sys.modules[name].__file__ for name in ('ps_common', 'rt_common', 'ssl_lib', 'ssl_data',
                                                              'run_analysis', 'ssl_stages')}
    modules.update(G_run=G.__file__, R_run=lib.R.__file__, Pos_run=Pos.__file__, Phase=lib.Phase.__file__,
                   A_run=A.__file__, fusion_utils=lib.FU.__file__)
    inputs = [G.HERE / 'FREEZE.json']
    for bench in lib.BENCHES:
        inputs += [Pos.REPLAY / f'{bench}_dev.npz', G.HERE / f'FROZEN_{bench}_dev.npz',
                   A.HERE / f'{bench}_SYNTHETIC.npz', A.REF / f'RULES_{bench}.npz']
    freeze = dict(
        scope='Stage B1: every arm fitted label-free and frozen before any correctness field of a new arm was read',
        candidate='SynCal-step0-stable-v1', protocol_sha256=lib.sha(here / 'PROTOCOL.md'), labels_read=False,
        python=platform.python_version(), numpy=np.__version__,
        code_sha256={p.name: lib.sha(p) for p in code},
        modules_sha256={name: dict(path=str(path), sha256=lib.sha(path)) for name, path in modules.items()},
        inputs_sha256={str(p.relative_to(lib.ROOT)): lib.sha(p) for p in inputs},
        constants=dict(B_consensus=lib.B_CONSENSUS, seed_consensus=lib.SEED_CONSENSUS, threshold=lib.THRESHOLD,
                       seed_p2=lib.SEED_P2, n_p2=lib.N_P2, p3_seeds=list(lib.P3_SEEDS), seed_stability=lib.SEED_STABILITY,
                       n_outer=lib.N_OUTER, n_inner=lib.N_INNER, seed_cross=lib.SEED_CROSS, draws=lib.DRAWS,
                       seed_boot=lib.SEED_BOOT, margin_prmb=lib.MARGIN_PRMB, trio=list(lib.TRIO)),
        benchmarks={})
    for bench in lib.BENCHES:
        arms = lib.load_json(here / f'B1_ARMS_{bench}.json')
        stab = lib.load_json(here / f'B1_STABILITY_{bench}.json')
        assert arms['labels_read'] is False and stab['labels_read'] is False
        files = {}
        for name, record in ((f'FROZEN_{bench}_dev.npz', arms), (f'FROZEN_{bench}_stability.npz', stab)):
            assert lib.sha(here / name) == record['frozen_sha256'], name
            files[name] = record['frozen_sha256']
        for name in (f'B1_ARMS_{bench}.json', f'B1_STABILITY_{bench}.json'):
            files[name] = lib.sha(here / name)
        freeze['benchmarks'][bench] = dict(files=files, arms=arms, stability={k: v for k, v in stab.items()
                                                                              if k != 'frozen_sha256'})
    text = json.dumps(freeze, indent=1, allow_nan=False) + '\n'  # serialize first: a failure leaves no partial file
    with (here / 'FREEZE.json').open('x', encoding='utf-8') as handle:
        handle.write(text)
    print('FREEZE.json written', lib.sha(here / 'FREEZE.json'))


if __name__ == '__main__':
    main()
