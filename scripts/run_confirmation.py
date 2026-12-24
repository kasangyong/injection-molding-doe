"""Judge the pre-registered confirmation experiment (docs/phases/confirmation-protocol.md).

Reads data/confirmation/confirmation_runs.csv (schema in the protocol). Until that file exists this script only
prints the run plan. Models are the frozen ones fit on batches 1-768; nothing is refit on confirmation data.
Checks that the criteria file is the registered one, writes reports/confirmation_result.json once and refuses to
overwrite it.
"""

from __future__ import annotations

import hashlib
import json
import sys

import numpy as np
import pandas as pd

from doe import config, confirm, design, fit, io

CRIT = config.ROOT / "docs" / "phases" / "confirmation_criteria.json"
RUNS = config.ROOT / "data" / "confirmation" / "confirmation_runs.csv"
RESULT = config.ROOT / "reports" / "confirmation_result.json"
# SHA-256 of the registered criteria file, line endings normalised to \n
CRIT_SHA256 = "84f6633a2f84b1e60790218ca8ecce5f4835fef7f311904c01d1818888499cab"


def text_sha256(path: str) -> str:
    with open(path, encoding="utf-8-sig") as fh:  # a BOM or CRLF line endings do not count as changes
        text = fh.read().replace("\r\n", "\n")
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


if text_sha256(str(CRIT)) != CRIT_SHA256:
    sys.exit("confirmation_criteria.json differs from the registered file: the verdict would be invalid")
crit = json.loads(CRIT.read_text(encoding="utf-8-sig"))
if not RUNS.exists():
    print(f"no run sheet at {RUNS.relative_to(config.ROOT)}: nothing to judge yet. Points to run:")
    for name, p in crit["points"].items():
        print(f"  {name}: " + ", ".join(f"{f}={p[f]}" for f in config.FACTORS))
    sys.exit(0)
if RESULT.exists():
    sys.exit(f"{RESULT.relative_to(config.ROOT)} exists: the confirmation was already judged once")

df = io.load()
fitted = fit.fit_all(df)
sealed = json.loads(config.CRITERIA.read_text(encoding="utf-8"))["models"]["terms"]["w_mean"]
if fitted.terms["w_mean"] != sealed:
    sys.exit("weight model differs from the sealed validation model")


def predict(frame: pd.DataFrame) -> np.ndarray:
    return np.asarray(fitted.rsm["w_mean"].predict(design.code(frame).to_numpy()))


res = confirm.verdicts(pd.read_csv(RUNS), predict, crit)
RESULT.write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
print(json.dumps(res, indent=2, ensure_ascii=False))
