"""Shared pieces of the VPPO first-error Stage A experiment (2026-12-05).

VPPO = "Save the Good Prefix" (arXiv 2601.18984). Rollout prompt (paper App. D.1), step parser
("Step k" literal markers), boxed-answer extraction and grading.
No correctness label is used by any scorer; labels go only to evaluator files.
"""
import re

SYSTEM_PROMPT = ("You are a helpful assistant, Please solve the problem step by step and follow this layout: "
                 "Step 1: ...\nStep 2: ...\n...\nAt the end, output the final answer using the exact format: "
                 "\\boxed{your_answer}.")
# Base models have no chat template: plain-text form of the same instruction.
BASE_TEMPLATE = SYSTEM_PROMPT + "\n\nProblem: {problem}\n\nSolution:\nStep 1:"

STEP_RE = re.compile(r"(?:^|\n)\s*(?:\*\*)?Step\s+(\d+)\s*(?:\*\*)?\s*[:.]", re.I)


def split_steps(text: str, prefilled_step1: bool = True):
    """Split a response into steps at literal 'Step k:' markers. Returns list of step strings
    (marker included) or None when fewer than 2 markers / numbering is not 1..K."""
    body = ("Step 1:" + text) if prefilled_step1 else text
    ms = list(STEP_RE.finditer(body))
    if len(ms) < 2:
        return None
    nums = [int(m.group(1)) for m in ms]
    if nums != list(range(1, len(nums) + 1)):
        return None
    cuts = [m.start() for m in ms] + [len(body)]
    steps = [body[cuts[i]:cuts[i + 1]].strip() for i in range(len(ms))]
    return steps if all(steps) else None


def last_boxed(text: str):
    i = text.rfind("\\boxed{")
    if i < 0:
        return None
    j, depth, out = i + len("\\boxed{"), 1, []
    while j < len(text):
        c = text[j]
        if c == "{":
            depth += 1
        elif c == "}":
            depth -= 1
            if depth == 0:
                return "".join(out).strip()
        out.append(c)
        j += 1
    return None


def truncate_after_box(text: str):
    """Cut generation after the first complete final \\boxed{...} (base models keep going)."""
    i = text.find("\\boxed{")
    if i < 0:
        return text
    depth, j = 0, i + len("\\boxed")
    while j < len(text):
        if text[j] == "{":
            depth += 1
        elif text[j] == "}":
            depth -= 1
            if depth == 0:
                end = text.find("\n", j)
                return text if end < 0 else text[:end]
        j += 1
    return text


def _norm(s: str) -> str:
    s = s.strip().strip("$").replace("\\!", "").replace("\\,", "").replace("\\ ", "")
    s = s.replace("dfrac", "frac").replace("tfrac", "frac").replace("\\left", "").replace("\\right", "")
    s = re.sub(r"\\text\{\s*([^}]*)\}", r"\1", s)
    s = s.replace("^\\circ", "").replace("^{\\circ}", "").replace("\\%", "").replace("%", "")
    s = re.sub(r"\s+", "", s).rstrip(".")
    return s


def is_correct(pred, gold) -> bool:
    """math_verify when installed (preferred, logged by caller); else normalized string match."""
    if pred is None or gold is None:
        return False
    try:
        from math_verify import parse, verify
        return bool(verify(parse("$" + gold + "$"), parse("$" + pred + "$")))
    except ImportError:
        return _norm(pred) == _norm(gold)


def grader_name() -> str:
    try:
        import math_verify  # noqa: F401
        return "math_verify"
    except ImportError:
        return "normalized_string"
