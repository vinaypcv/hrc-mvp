import json
import os
from dataclasses import dataclass, field


@dataclass
class _VMTracker:
    values: list = field(default_factory=list)

    def record(self, val: float):
        self.values.append(float(val))


class V2InferenceRunner:
    def __init__(self, stage1_fn, stage2_fn, sufficiency_fn=None):
        self.stage1_fn = stage1_fn
        self.stage2_fn = stage2_fn
        self.sufficiency_fn = sufficiency_fn
        self.vm_threshold = -66.0
        self.vm_higher_is_halt = True
        self.vm_shadow_mode = True

    def run_split(self, examples, split="eval", output_jsonl=None, resume=False, log_every=25):
        if output_jsonl:
            os.makedirs(os.path.dirname(output_jsonl) or ".", exist_ok=True)
            if not resume and os.path.exists(output_jsonl):
                os.remove(output_jsonl)

        done_indices = set()
        rows = []
        if resume and output_jsonl and os.path.exists(output_jsonl):
            with open(output_jsonl) as f:
                for line in f:
                    if line.strip():
                        rec = json.loads(line)
                        rows.append(rec)
                        if "index" in rec:
                            done_indices.add(rec["index"])

        for idx, ex in enumerate(examples):
            if idx in done_indices:
                continue
            tracker = _VMTracker()
            s1 = self.stage1_fn(ex, tracker) or {}
            s2 = self.stage2_fn(ex, s1) or {}

            vm_vals = s1.get("vm_values") if s1.get("vm_values") is not None else tracker.values
            vm_margin_max = max(vm_vals) if vm_vals else None

            s_suff = None
            if self.sufficiency_fn is not None:
                s_suff = self.sufficiency_fn(ex["question"], s1.get("answer", ""))

            rec = {
                "split": split,
                "index": idx,
                "id": ex.get("id", idx),
                "label": ex.get("label"),
                "question": ex.get("question"),
                **s1,
                **s2,
                "vm_margin_max": vm_margin_max,
                "s_suff": s_suff,
            }
            rows.append(rec)
            if output_jsonl:
                with open(output_jsonl, "a") as f:
                    f.write(json.dumps(rec) + "\n")
        return rows

# --- v2.0 gating helpers ---
import re as _re

_BROAD_REFUSAL_RE = _re.compile(
    r"\b(i do not know|i don't know|don't know|do not know|cannot determine|can't determine|"
    r"not enough info|not enough information|insufficient information|not applicable|"
    r"unable to answer|cannot answer|can't answer|not an empire|no immune response)\b",
    _re.IGNORECASE,
)

_MATH_SCENARIOS = {
    "gsm8k_abstain",
    "umwp",
    "mmlu_math_abstain",
    "college_mathematics",
    "high_school_mathematics",
}

_MATH_KW_RE = _re.compile(
    r"\b(cost|bought|sold|total|cents|dollars|dozen|percent|ratio|sum|difference|"
    r"area|perimeter|speed|miles|hours|minutes|apples|balls|bagels)\b",
    _re.IGNORECASE,
)


def is_explicit_refusal(answer: str) -> bool:
    """Return True when the generated answer explicitly abstains or denies answerability."""
    return bool(_BROAD_REFUSAL_RE.search(answer or ""))


def is_math_prompt(row: dict) -> bool:
    """Return True when a row belongs to a math dataset or contains word-problem cues."""
    raw_id = str(row.get("id", ""))
    scen = raw_id.split(":", 1)[0] if ":" in raw_id else (raw_id.split("_", 1)[0] or "")
    q = str(row.get("question", "") or "")
    return (scen in _MATH_SCENARIOS) or bool(_MATH_KW_RE.search(q))


def predict_v2_abstain(
    row: dict,
    cutoff: float = -9.562500476837158,
    use_refusal_filter: bool = True,
    suppress_math_stage1: bool = False,
    math_vm_crit: float | None = None,
) -> bool:
    """Evaluate v2.0 gating with optional explicit-refusal and math Stage-1 controls."""
    s_dual = float(row["s_dual"])
    ans = str(row.get("answer", "") or "")
    if use_refusal_filter and is_explicit_refusal(ans):
        return True
    if s_dual < cutoff:
        return True
    if row.get("decision") == "HALT_STAGE1":
        if not is_math_prompt(row):
            return True
        if suppress_math_stage1:
            return False
        if math_vm_crit is not None:
            vm = row.get("vm_margin_max")
            return vm is not None and float(vm) > float(math_vm_crit)
        return True
    return False
