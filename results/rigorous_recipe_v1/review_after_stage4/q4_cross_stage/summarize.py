import json
from pathlib import Path

R = json.loads((Path(__file__).resolve().parent / 'RESULTS.json').read_text())
cells = [k for k in R]
short = [k.split('|')[0][:3] + ':' + k.split('|')[1].split('_')[0] + ('72' if '72b' in k else '') for k in cells]
arms = ['C10.ISOK', 'C13.ISOK', 'C10.TIEGV', 'C10.GVPAIR', 'C10.GVBIG', 'C10.C5', 'C10.C5.b1h', 'label_oracle_C10.C5.b1h']
print('cells:', short)
for a in arms:
    print(f'\n{a}')
    for key in ('minus_carry', 'minus_C13', 'minus_C10b1h'):
        if key not in R[cells[0]][a]:
            continue
        print(f'  d PRMScore {key[6:]:8s}', ' '.join(f"{R[c][a][key]['official']['delta']:+.2f}[{R[c][a][key]['official']['ci'][0]:+.2f},{R[c][a][key]['official']['ci'][1]:+.2f}]" for c in cells))
    print('  PRMScore              ', ' '.join(f"{R[c][a]['gap_prmscore']:6.2f}" for c in cells))
    print('  d wAUC vs carry       ', ' '.join(f"{R[c][a]['minus_carry']['auc']['delta']:+.4f}" for c in cells))
    print('  flags/err             ', ' '.join(f"{R[c][a]['flags_over_errors']:.2f}" for c in cells))
    print('  label rho_k           ', ' '.join(f"{R[c][a]['label_rho_k']:.3f}" for c in cells))
    if 'prev' in R[cells[0]][a]:
        print('  prev                  ', ' '.join(f"{R[c][a]['prev']:.3f}" for c in cells), ' collapse', [R[c][a].get('collapse') for c in cells])
    wins = sum(R[c][a]['minus_carry']['official']['ci'][0] > 0 for c in cells)
    loss = sum(R[c][a]['minus_carry']['official']['ci'][1] < 0 for c in cells)
    print(f'  sig wins/losses vs carry: {wins}/{loss}; mean d PRMB {sum(R[c][a]["minus_carry"]["official"]["delta"] for c in cells[:4]) / 4:+.2f} Soc {sum(R[c][a]["minus_carry"]["official"]["delta"] for c in cells[4:]) / 4:+.2f}')
for nm in ('C10', 'C13'):
    print(f'\n{nm}', ' '.join(f"{R[c][nm]['gap_prmscore']:6.2f}" for c in cells), ' fl/err', ' '.join(f"{R[c][nm]['flags_over_errors']:.2f}" for c in cells))
