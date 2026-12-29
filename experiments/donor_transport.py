"""Only prompt strings travel to the teacher. Restore evaluator IDs locally."""
from hashlib import sha256
import random
import re

from experiments import donor_grade, donor_inputs

ORDER = {"calibration": 848000, "eval": 848500}


def _ordered(split):
    rows = donor_inputs.build_v2_rows(split)
    items, _ = donor_inputs.split_inputs(rows)
    random.Random(ORDER[split]).shuffle(items)
    return items


def prompts(split):
    return [item["prompt"] for item in _ordered(split)]


def score(split, replies):
    aligned = []
    for item, reply in zip(_ordered(split), replies, strict=True):
        if set(reply) != {"prompt", "tokens", "answer"}:
            raise ValueError("unexpected reply fields")
        if reply["prompt"] != sha256(item["prompt"].encode()).hexdigest():
            raise ValueError("wrong prompt or transport order")
        if not re.fullmatch("[0-9a-f]{64}", reply["tokens"]):
            raise ValueError("invalid input digest")
        aligned.append({"item_id": item["item_id"], "answer": reply["answer"]})
    return donor_grade.grade(aligned, split=split)
