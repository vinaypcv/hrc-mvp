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
