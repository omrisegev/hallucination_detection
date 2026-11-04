import sys, json
sys.path.insert(0, '/Users/osegev/Desktop/hallucination_detection/.worktrees/rigorous-recipe/results/rigorous_recipe_v1/orientation_c10')
import numpy as np, run as R
F = {('prmbench','qwen_prm_7b','R1'):[8,10],('prmbench','qwen_prm_72b','R1'):[10],('prmbench','rlhflow_prm','R1'):[8],
     ('prmbench','qwen_prm_7b','R0'):[9],('prmbench','qwen_prm_72b','R0'):[10],('prmbench','rlhflow_prm','R0'):[8],
     ('socratic','qwen_prm_7b','R0'):[12],('socratic','rlhflow_prm','R0'):[13]}
out = {}
for (b,p,rep), cols in F.items():
    c, _, X, ab, _ = R.W.load(b,p,rep); s, g, _ = R.C.lsml(X, X[:,0])
    grp = {int(j): np.flatnonzero(g == g[j]).tolist() for j in cols}
    out[f'{b}|{p}|{rep}'] = {int(j): dict(c4_flipped_by_s=bool(np.corrcoef(X[:,j], s)[0,1] < 0),
        group_c4_flips=[int(m) for m in grp[j] if m > 0 and np.corrcoef(X[:,m], s)[0,1] < 0]) for j in cols}
    print(b,p,rep,out[f'{b}|{p}|{rep}'], flush=True)
json.dump(out, open('/Users/osegev/Desktop/hallucination_detection/.worktrees/rigorous-recipe/results/rigorous_recipe_v1/orientation_c10/c4_sign_diag.json','w'), indent=1)
