"""P2-lite advantage hook (recipe GRPO-maskfb-syncal-simple-current-v1; scorer = current policy per Omri 2026-12-06 23:06 UTC; P2_SCORER=frozen keeps Qwen3-4B-Base).

Wraps verl v1 PPOTrainer._compute_advantage. The original computes GRPO without std (algorithm.norm_adv_by_std_in_grpo
=False) and writes the advantages; this wrapper then changes ONLY rollouts the verifier marked wrong whose advantage is
negative (their group has a correct rollout):
  P2_ARM=mask    advantage kept on the tokens of the steps the frozen detector flags (GAP and G > TAU), 0 elsewhere.
  P2_ARM=random  the detector runs identically; the same answer gets randomly drawn steps instead, matched to the
                 detector's penalized token count and to the batch's flag-position histogram (label-free).
  Fallback (both arms): no flagged step, or the response does not parse into 'Step k:' steps -> GRPO unchanged.
Correct rollouts are never changed. Loss aggregation stays token-mean over all response tokens (zeros stay in the
denominator). The detector reads no label; the verifier decides only which rollouts are wrong, as in GRPO.
Every step writes P2_OUT/steps/step_<n>.jsonl.gz (one row per targeted rollout) and adds p2/* metrics."""
import gzip, hashlib, json, os, shutil, subprocess, time
import numpy as np

ARM = os.environ.get('P2_ARM', 'grpo')
# P2_SCORER=current (Omri 2026-12-06 23:06 UTC): the telemetry model is the policy that generated this batch, exported
# each step from the actor; recipe PARAMS/TAU stay the Stage-A B-self ones. P2_SCORER=frozen: Qwen3-4B-Base throughout.
SCORER = os.environ.get('P2_SCORER', 'current')


def patch():
    if ARM == 'grpo':
        print('[p2] arm grpo: no patch', flush=True)
        return
    assert ARM in ('mask', 'random'), ARM
    from verl.trainer.ppo.v1 import trainer_base as TB
    if getattr(TB.PPOTrainer, '_p2_patched', False):
        return
    assert SCORER in ('current', 'frozen'), SCORER
    if SCORER == 'current':
        from p2_worker import P2ActorRolloutRefWorker
        TB.ActorRolloutRefWorker = P2ActorRolloutRefWorker   # adds the hf-only 'p2_scorer_' save in the workers
    orig = TB.PPOTrainer._compute_advantage

    def wrapped(self, batch, metrics):
        batch = orig(self, batch, metrics)
        apply_p2(self, batch, metrics)
        return batch

    TB.PPOTrainer._compute_advantage = wrapped
    TB.PPOTrainer._p2_patched = True
    print(f'[p2] arm {ARM}, scorer {SCORER}: PPOTrainer._compute_advantage wrapped', flush=True)


_TB = None


def _score(work, model=None):
    env = _clean_env()
    if model:
        env['P2_SCORER_MODEL'] = model
    cp = subprocess.run(['bash', os.path.join(os.environ['P2_CODE'], 'score_batch.sh'), work], env=env,
                        capture_output=True, text=True, timeout=3600)
    if cp.returncode != 0:
        keep = os.path.join(os.environ['P2_OUT'], 'failed_' + os.path.basename(work))
        os.makedirs(keep, exist_ok=True)
        for fn in os.listdir(work):
            if fn.endswith(('.log', '.json')):
                shutil.copy(os.path.join(work, fn), keep)
        man = os.path.join(work, 'run', 'manifest.json')
        if os.path.exists(man):
            shutil.copy(man, os.path.join(keep, 'run_manifest.json'))
        raise RuntimeError(f'[p2] scorer failed in {work} (rc {cp.returncode}), logs kept in {keep}: {cp.stdout[-2000:]} {cp.stderr[-4000:]}')
    res = json.load(open(os.path.join(work, 'FLAGS.json')))
    return {u: a['flagged'] for u, a in res['answers'].items()}, json.load(open(os.path.join(work, 'TIMING.json')))


def _clean_env():
    env = {k: v for k, v in os.environ.items() if k not in ('VIRTUAL_ENV', 'PYTHONPATH', 'PYTHONNOUSERSITE', 'PYTHONHOME')}
    venv_bin = os.path.dirname(os.environ.get('P2_VENV_PYTHON', '/nonexistent/x'))
    env['PATH'] = ':'.join(p for p in env.get('PATH', '').split(':') if p != venv_bin)
    env['PYTHONUSERBASE'] = os.environ['P2_PYUSERBASE']
    env['CUDA_VISIBLE_DEVICES'] = os.environ.get('P2_SCORER_GPU', '0')
    env['P2_CODE'] = os.environ['P2_CODE']
    return env


def apply_p2(self, batch, metrics):
    global _TB
    import torch
    import transfer_queue as tq
    from tensordict import TensorDict
    from p2_common import TokenBytes, parse, problem_from_prompt, flagged_mask, position_weights, random_matched_steps
    t0 = time.time()
    tok = self.tokenizer
    if _TB is None:
        _TB = TokenBytes(tok)
    step = int(self.global_steps)
    keys, pid = batch.keys, batch.partition_id
    d = tq.kv_batch_get(keys=keys, partition_id=pid,
                        select_fields=['advantages', 'response_mask', 'responses', 'prompts', 'rm_scores'])
    adv = [a.clone() for a in d['advantages'].unbind()]
    resp = d['responses'].unbind()
    prm = d['prompts'].unbind()
    score = [float(x.sum()) for x in d['rm_scores'].unbind()]
    n = len(adv)
    targets = [i for i in range(n) if score[i] < 0.5 and float(adv[i].min()) < 0]
    out_dir = os.path.join(os.environ['P2_OUT'], 'steps'); os.makedirs(out_dir, exist_ok=True)
    work = os.path.join(os.environ['P2_WORK'], f'step_{step:05d}')
    if os.path.exists(work):
        shutil.rmtree(work)
    os.makedirs(work)
    info, rows, answers = {}, [], []
    for i in targets:
        r = resp[i]
        assert len(r) == len(adv[i]), (len(r), len(adv[i]))
        p = parse(r.tolist(), _TB)
        problem = problem_from_prompt(tok.decode(prm[i].tolist(), skip_special_tokens=True))
        uid = f's{step}_{i}'
        info[i] = dict(uid=uid, p=p, problem=problem)
        if p['steps'] is not None:
            rows.append(dict(uid=uid, qid=hashlib.sha1(problem.encode()).hexdigest()[:12], k=i, problem=problem,
                             response=p['text'], steps=p['steps']))
            answers.append(dict(uid=uid, question=problem, steps=p['steps'], group=rows[-1]['qid']))
    flags, timing = {}, {}
    if answers:
        with open(os.path.join(work, 'rollouts.jsonl'), 'w') as f:
            for r in rows:
                f.write(json.dumps(r) + '\n')
        json.dump(answers, open(os.path.join(work, 'answers_C.json'), 'w'))
        model = None
        if SCORER == 'current':
            ts = time.time()
            ck = os.path.join(os.environ['P2_WORK'], f'p2_scorer_{step:05d}')
            shutil.rmtree(ck, ignore_errors=True)
            self.actor_rollout_wg.save_checkpoint(ck, None, step, None)   # weights that generated this batch
            model = os.path.join(ck, 'huggingface')
            assert os.path.exists(os.path.join(model, 'config.json')), model
            save_s = time.time() - ts
        flags, timing = _score(work, model)
        assert set(flags) == {a['uid'] for a in answers}, 'scorer lost answers'
        if SCORER == 'current':
            timing['export_s'] = round(save_s, 1)
            if step == 1:   # fidelity: at step 1 the exported policy IS the base model, so flags must match
                w0 = work + '_frozen'
                shutil.rmtree(w0, ignore_errors=True); shutil.copytree(work, w0, ignore=shutil.ignore_patterns('run', 'bank', 'STEPS.npz', 'FLAGS.json', 'TIMING.json', '*.log'))
                f0, _ = _score(w0, None)
                agree = sum(f0[u] == flags[u] for u in flags) / len(flags)
                timing['step1_frozen_agree'] = agree
                print(f'[p2] step-1 fidelity: exported-policy flags equal base-model flags on {agree:.4f} of {len(flags)} answers', flush=True)
                shutil.rmtree(w0, ignore_errors=True)
            shutil.rmtree(os.path.dirname(model), ignore_errors=True)
    # random-arm position histogram from the detector's own flags in this batch (label-free)
    flagged_targets = [i for i in targets if info[i]['p']['steps'] is not None and flags.get(info[i]['uid'])]
    weights = position_weights([flags[info[i]['uid']] for i in flagged_targets],
                               [len(info[i]['p']['steps']) for i in flagged_targets])
    seed = int(os.environ.get('P2_SEED', '0'))
    recs = []
    stats = dict(n_rollouts=n, n_targets=len(targets), n_unparsed=0, n_noflag=0, n_masked=0, tok_target=0, tok_penalized=0,
                 tok_detector=0, tok_random=0)
    for i in targets:
        p, uid = info[i]['p'], info[i]['uid']
        T = int(len(adv[i]))
        stats['tok_target'] += T
        rec = dict(uid=uid, step=step, row=i, problem=info[i]['problem'], text=p['text'], n_tokens=T,
                   steps=None if p['steps'] is None else len(p['steps']), adv=float(adv[i].min()))
        if p['steps'] is None:
            stats['n_unparsed'] += 1; stats['tok_penalized'] += T; rec['mode'] = 'fallback_unparsed'
        elif not flags.get(uid):
            stats['n_noflag'] += 1; stats['tok_penalized'] += T; rec['mode'] = 'fallback_noflag'; rec['flagged'] = []
        else:
            fl = flags[uid]
            m = flagged_mask(p['owner'], fl)
            stats['tok_detector'] += int(m.sum())
            rec['flagged'] = fl
            if ARM == 'random':
                rng = np.random.default_rng([seed, step, i])
                chosen, tot = random_matched_steps(p['owner'], len(p['steps']), int(m.sum()), weights, rng)
                m = flagged_mask(p['owner'], chosen)
                rec['random_steps'] = chosen
                stats['tok_random'] += int(m.sum())
            mt = torch.as_tensor(m, dtype=adv[i].dtype, device=adv[i].device)
            adv[i] = adv[i] * mt
            stats['n_masked'] += 1; stats['tok_penalized'] += int(m.sum()); rec['mode'] = ARM
            rec['penalized_tokens'] = int(m.sum())
        recs.append(rec)
    new = torch.nested.as_nested_tensor(adv, layout=torch.jagged)
    tq.kv_batch_put(keys=keys, partition_id=pid, fields=TensorDict({'advantages': new, 'returns': new}, batch_size=n))
    with gzip.open(os.path.join(out_dir, f'step_{step:05d}_{os.getpid()}_{int(t0)}.jsonl.gz'), 'wt') as f:
        for r in recs:
            f.write(json.dumps(r) + '\n')
    shutil.rmtree(work, ignore_errors=True)
    nt = max(stats['n_targets'], 1)
    metrics.update({
        'p2/targets': stats['n_targets'], 'p2/frac_unparsed': stats['n_unparsed'] / nt,
        'p2/frac_noflag': stats['n_noflag'] / nt, 'p2/frac_masked': stats['n_masked'] / nt,
        'p2/penalized_token_frac': stats['tok_penalized'] / max(stats['tok_target'], 1),
        'p2/random_to_detector_tokens': (stats['tok_random'] / stats['tok_detector']) if ARM == 'random' and stats['tok_detector'] else 1.0,
        'p2/seconds': time.time() - t0, **{f'p2/time_{k}': v for k, v in timing.items()}})
    print('[p2]', step, json.dumps(stats), json.dumps(timing), f'{time.time() - t0:.1f}s', flush=True)
