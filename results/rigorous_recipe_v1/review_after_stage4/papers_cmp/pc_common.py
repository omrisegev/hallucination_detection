"""Shared loader for the paper-comparison scratch study (read-only on the repo).

Loads the rigorous-recipe stage modules exactly as stage4_decision/run.py does, so C10 / C13 come from
markov_stage3/run.py:carry and the references from the same evaluator (E = prm_boost_collection_v1/evaluate_collection).
"""
import importlib.util
import os
import sys
from pathlib import Path

for _k in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(_k, '4')
os.environ.setdefault('COLLECTION_DATA', '/Users/osegev/Desktop/hd_collection_data')

WT = Path('/Users/osegev/Desktop/hallucination_detection/.worktrees/rigorous-recipe')
RR = WT / 'results/rigorous_recipe_v1'
OUT = Path(__file__).resolve().parent
sys.path.insert(0, str(WT))


def _load(name, path):
    s = importlib.util.spec_from_file_location(name, path); m = importlib.util.module_from_spec(s)
    sys.modules[name] = m; s.loader.exec_module(m); return m


S3 = _load('rr_markov_stage3_run', RR / 'markov_stage3/run.py')
G, W, E, S8, M, K = S3.G, S3.W, S3.E, S3.S8, S3.M, S3.K
