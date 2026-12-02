"""Q1: protocol/code/freeze hashes vs committed blobs, and commit/tag times vs output mtimes. Read-only (git show)."""
import hashlib
import json
import os
import subprocess
import time

ROOT = '/Users/osegev/Desktop/hallucination_detection'


def git(*args):
    return subprocess.run(['git', '-C', ROOT, *args], capture_output=True, check=True).stdout


def blob_sha(ref, path):
    try:
        return hashlib.sha256(git('show', f'{ref}:{path}')).hexdigest()
    except subprocess.CalledProcessError:
        return None


def file_sha(path):
    p = os.path.join(ROOT, path)
    return hashlib.sha256(open(p, 'rb').read()).hexdigest() if os.path.exists(p) else None


def mtime(path):
    return time.strftime('%m-%d %H:%M:%S', time.localtime(os.path.getmtime(os.path.join(ROOT, path))))


def commit_time(ref):
    return git('log', '-1', '--format=%ad', '--date=format:%m-%d %H:%M:%S', ref).decode().strip()


rows = []


def check(label, want, ref, path):
    got_ref = blob_sha(ref, path) if ref else None
    got_now = file_sha(path)
    rows.append((label, ref, path, want[:12] if want else None, (got_ref or '-')[:12], (got_now or '-')[:12],
                 (want == got_ref) if ref else None, want == got_now))


# ---- Step 534
D534 = 'results/ssl_corrected_global_score_v1_2026-12-01'
fz = json.load(open(f'{ROOT}/{D534}/FREEZE.json'))
rt = json.load(open(f'{ROOT}/{D534}/RESULT_TEST.json'))
check('534 protocol @stage0', fz['protocol_sha256'], 'corrected-global-stage0', f'{D534}/PROTOCOL.md')
check('534 protocol @stage2 (RESULT_TEST)', rt['protocol_sha256'], 'corrected-global-stage2', f'{D534}/PROTOCOL.md')
check('534 run.py @stage1', fz['script_sha256'], 'corrected-global-stage1', f'{D534}/run.py')
check('534 run.py present at stage0?', fz['script_sha256'], 'corrected-global-stage0', f'{D534}/run.py')
for bench, meta in fz['benchmarks'].items():
    for side in ('dev', 'test'):
        check(f'534 FROZEN {bench} {side} @stage1', meta['sides'][side]['sha256'], 'corrected-global-stage1',
              f'{D534}/FROZEN_{bench}_{side}.npz')
check('534 FREEZE.json @stage1 (RESULT_TEST)', rt['freeze_sha256'], 'corrected-global-stage1', f'{D534}/FREEZE.json')
check('534 stage2.py @stage2 (RESULT_TEST)', rt['script_sha256'], 'corrected-global-stage2', f'{D534}/stage2.py')
for path, h in fz['inputs_sha256'].items():
    check(f'534 input {os.path.basename(path)} (now)', h, None, path)
for path, h in rt['inputs_sha256'].items():
    check(f'534 stage2 input {os.path.basename(path)} (now)', h, None, path)

# ---- Step 536
D536 = 'results/ssl_full_answer_clean_host_v1_2026-12-02'
am = json.load(open(f'{ROOT}/{D536}/AMENDMENT_1.json'))
gates = json.load(open(f'{ROOT}/{D536}/GATES.json'))
check('536 protocol (old) @stageA', am['old_protocol_sha256'], 'fullanswer-cleanhost-stageA', f'{D536}/PROTOCOL.md')
check('536 protocol (new) @stageA2', am['new_protocol_sha256'], 'fullanswer-cleanhost-stageA2', f'{D536}/PROTOCOL.md')
check('536 GATES.json @stageA', am['gates_json_sha256'], 'fullanswer-cleanhost-stageA', f'{D536}/GATES.json')
for name, h in am['frozen_code_sha256'].items():
    check(f'536 {name} @stageA', h, 'fullanswer-cleanhost-stageA', f'{D536}/{name}')
check('536 study.py @stageA2', am['study_sha256'], 'fullanswer-cleanhost-stageA2', f'{D536}/study.py')
check('536 study.py present at stageA?', am['study_sha256'], 'fullanswer-cleanhost-stageA', f'{D536}/study.py')
res536 = json.load(open(f'{ROOT}/{D536}/RESULT.json'))
hashes536 = {k: v for k, v in res536.items() if 'sha' in k.lower()}
print('536 RESULT.json hash fields:', json.dumps(hashes536)[:1500])
gp = gates.get('protocol_sha256') or gates.get('protocol', {})
print('536 GATES.json protocol field:', str(gp)[:200])

# ---- Step 537
D537 = 'results/ssl_step0_stable_partition_v1_2026-12-02'
f7 = json.load(open(f'{ROOT}/{D537}/FREEZE.json'))
b2 = json.load(open(f'{ROOT}/{D537}/B2_SCORES.json'))
check('537 protocol @stageB1', f7['protocol_sha256'], 'step0-stable-stageB1', f'{D537}/PROTOCOL.md')
check('537 protocol @stageA (expect differ)', f7['protocol_sha256'], 'step0-stable-stageA', f'{D537}/PROTOCOL.md')
for name, h in f7['code_sha256'].items():
    check(f'537 code {name} @stageB1', h, 'step0-stable-stageB1', f'{D537}/{name}')
check('537 FREEZE.json @stageB1 (B2)', b2['freeze_sha256'], 'step0-stable-stageB1', f'{D537}/FREEZE.json')
check('537 stageB2_score.py @stageB2 (B2)', b2['script_sha256'], 'step0-stable-stageB2', f'{D537}/stageB2_score.py')
check('537 stageB2_score.py present at B1?', b2['script_sha256'], 'step0-stable-stageB1', f'{D537}/stageB2_score.py')
for name, meta in f7['modules_sha256'].items():
    p = meta['path']
    h = hashlib.sha256(open(p, 'rb').read()).hexdigest() if os.path.exists(p) else None
    rows.append((f'537 module {name} (now)', None, p.replace(ROOT + '/', ''), meta['sha256'][:12], '-', (h or 'MISSING')[:12],
                 None, h == meta['sha256']))
files = f7['benchmarks']['processbench']['files']
print('537 FREEZE files keys:', list(files.keys())[:10] if isinstance(files, dict) else type(files))
for bench in ('processbench', 'prmbench'):
    for rel, h in f7['benchmarks'][bench]['files'].items():
        path = rel if rel.startswith('results/') else f'{D537}/{rel}'
        check(f'537 frozen {bench} {os.path.basename(rel)} @stageB1', h, 'step0-stable-stageB1', path)

print(f"{'check':52s} {'ref':30s} {'want':12s} {'at_ref':12s} {'now':12s} ref_ok now_ok")
for r in rows:
    print(f'{r[0]:52s} {str(r[1]):30s} {str(r[3]):12s} {r[4]:12s} {r[5]:12s} {str(r[6]):6s} {r[7]}')

print('\n== commit times')
for t in ('corrected-global-stage0', 'corrected-global-stage1', 'corrected-global-stage2', 'corrected-global-stage3',
          'placebo-clean-host-2026-12-02', 'step0-stable-stageA', 'fullanswer-cleanhost-stageA',
          'fullanswer-cleanhost-stageA2', 'fullanswer-cleanhost-stageB', 'step0-stable-stageB1', 'step0-stable-stageB2'):
    print(f'{t:32s} {commit_time(t)}')
print('\n== key output mtimes')
for p in (f'{D534}/PROTOCOL.md', f'{D534}/run.py', f'{D534}/FREEZE.json', f'{D534}/RESULT_DEV.json',
          f'{D534}/RESULT_TEST.json', f'{D536}/PROTOCOL.md', f'{D536}/GATES.json', f'{D536}/AMENDMENT_1.json',
          f'{D536}/study.py', f'{D536}/logs/DRY_RUN.json', f'{D536}/RESULT.json', f'{D537}/PROTOCOL.md',
          f'{D537}/FREEZE.json', f'{D537}/stageB2_score.py', f'{D537}/B2_SCORES.json',
          'results/ssl_clean_host_calibration_v1_2026-12-02/PROTOCOL.md',
          'results/ssl_clean_host_calibration_v1_2026-12-02/RESULT.json'):
    print(f'{mtime(p)}  {p}')
