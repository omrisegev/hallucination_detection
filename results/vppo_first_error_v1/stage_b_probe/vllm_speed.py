"""Stage B feasibility (no training): vLLM rollout speed of Qwen3-4B-Base on one B200, 128 prompts x 8, max 4096 tokens.
Prompt = VPPO base template (vppo_common.BASE_TEMPLATE); stop at a new 'Problem:' or EOS (the HF run also stopped at a
complete final boxed line, so this is an upper bound on tokens per rollout)."""
import json, sys, time
sys.path.insert(0, sys.argv[1])
from vppo_common import BASE_TEMPLATE, truncate_after_box
from vllm import LLM, SamplingParams
import torch, vllm
P = [json.loads(l) for l in open(sys.argv[2])][:128]
texts = [BASE_TEMPLATE.replace('{problem}', p['problem']) for p in P]
t0 = time.time()
llm = LLM(model='Qwen/Qwen3-4B-Base', dtype='bfloat16', gpu_memory_utilization=0.85, max_model_len=6144, seed=0)
t_load = time.time() - t0
sp = SamplingParams(n=8, temperature=1.0, top_p=1.0, max_tokens=4096, seed=0, stop=['\nProblem:'], logprobs=None)
t1 = time.time(); outs = llm.generate(texts, sp); t_gen = time.time() - t1
toks = [len(c.token_ids) for o in outs for c in o.outputs]
cut = [len(truncate_after_box(c.text)) < len(c.text) for o in outs for c in o.outputs]
rep = dict(vllm=vllm.__version__, torch=torch.__version__, cuda=torch.version.cuda, gpu=torch.cuda.get_device_name(0),
           n_seqs=len(toks), load_s=round(t_load, 1), gen_s=round(t_gen, 1), gen_tokens=sum(toks),
           tok_per_s=round(sum(toks) / t_gen), mean_tokens=round(sum(toks) / len(toks), 1),
           n_hit_max=sum(t >= 4096 for t in toks), share_text_after_box=round(sum(cut) / len(cut), 3),
           gpu_s_per_rollout=round(t_gen / len(toks), 3))
print('VLLM_SPEED', json.dumps(rep))
json.dump(rep, open(sys.argv[3], 'x'), indent=1)
