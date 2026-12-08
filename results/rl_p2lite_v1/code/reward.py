"""P2-lite verifier reward (all arms): Stage A grading. Text truncated after the first complete \boxed{...} line,
prediction = last box of that text, math_verify against the dataset's gold answer. 1.0 correct, 0.0 otherwise.
Same parse/verify calls as vppo_common.is_correct, with math_verify's DEFAULT timeouts (as in Stage A).

verl calls this from reward-loop threads, where math_verify's signal-based timeouts cannot run, and without them one
pathological expression hung the pilot (2026-12-07). So outside the main thread each comparison runs in a forked child
process, whose main thread has the default timeouts; the parent waits at most HARD_TIMEOUT_S and then kills the child.
A child that times out or dies scores 0.0, exactly what math_verify's own timeout gives in Stage A."""
import multiprocessing as mp
import threading
from math_verify import parse, verify
from vppo_common import truncate_after_box, last_boxed

HARD_TIMEOUT_S = 30.0
_CTX = mp.get_context('fork')
STATS = {'calls': 0, 'child_timeouts': 0}


def _correct_main(pred, gold):
    if pred is None or gold is None:
        return False
    return bool(verify(parse('$' + gold + '$'), parse('$' + pred + '$')))


def _child(conn, pred, gold):
    try:
        conn.send(_correct_main(pred, gold))
    except BaseException:
        conn.send(False)
    finally:
        conn.close()


def _correct(pred, gold):
    if pred is None or gold is None:
        return False
    if threading.current_thread() is threading.main_thread():
        return _correct_main(pred, gold)
    STATS['calls'] += 1
    r, w = _CTX.Pipe(duplex=False)
    p = _CTX.Process(target=_child, args=(w, pred, gold), daemon=True)
    p.start()
    w.close()
    ok = False
    try:
        if r.poll(HARD_TIMEOUT_S):
            ok = bool(r.recv())
        else:
            STATS['child_timeouts'] += 1
    except (EOFError, OSError):
        ok = False
    finally:
        r.close()
        if p.is_alive():
            p.kill()
        p.join(5)
    return ok


def compute_score(data_source, solution_str, ground_truth, extra_info=None, **kwargs):
    pred = last_boxed(truncate_after_box(solution_str))
    try:
        ok = _correct(pred, str(ground_truth))
    except Exception:
        ok = False
    return 1.0 if ok else 0.0
