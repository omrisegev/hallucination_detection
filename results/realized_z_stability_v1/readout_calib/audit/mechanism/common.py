import json, sys, pickle
from pathlib import Path
import numpy as np
from scipy.stats import rankdata
ROOT = Path('/home/user/hallucination_detection')
EXP = ROOT / 'results/realized_z_stability_v1/readout_calib'
sys.path.insert(0, str(ROOT / 'results/ssl_one_experiment_v1')); sys.path.insert(0, str(EXP))
import ssl_data as SD, ssl_lib as L, ssl_stages as S, run_analysis as RA
import calib as CB
from fusion import raw_with
W = CB.W; GOLD = CB.GOLD
OUT = Path(__file__).resolve().parent
ARMS = ('top10', 'global', 'per_channel')

def pools():
    split = json.load(open(W / 'inputs/SPLIT.json')); gold = {g['uid']: g for g in json.load(open(GOLD))}
    labels = json.load(open(W / 'inputs/prmbench_C_labels.json'))
    for bench in ('prmbench', 'processbench'):
        C = SD.load_pool(W, bench, 'C', split, gold, labels)
        edges = np.quantile(np.log(np.maximum(C.ntok, 1)), [1/3, 2/3])
        for side in ('dev', 'test'):
            yield bench, side, C.subset(C.side == side), edges
