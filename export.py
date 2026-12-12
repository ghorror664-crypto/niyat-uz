"""Export a deterministic browser model from the Python training pipeline."""
import json
from math import log
from pathlib import Path
from model import Router, samples


def export():
    model = Router(samples("train.tsv"))
    result = {}
    for label, counts in model.counts.items():
        result[label] = {
            "prior": log(model.docs[label] / model.docs.total()),
            "total": counts.total() + len(model.vocab),
            "counts": counts,
        }
    return "const niyat = " + json.dumps(result, sort_keys=True, ensure_ascii=False) + "\n"


if __name__ == "__main__":
    Path(__file__).with_name("docs").joinpath("weights.js").write_text(export(), encoding="utf8")
