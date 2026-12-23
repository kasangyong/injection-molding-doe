"""Paths and fixed analysis constants (docs/design/2026-12-23-plan.md)."""

from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "raw"
DATASET = RAW / "Dataset.csv"
DATASET_MD5 = "59bd6dacadbabc8de01eb2d73f36179a"
FIGURES = ROOT / "reports" / "figures"
TABLES = ROOT / "reports" / "tables"
PHASES = ROOT / "docs" / "phases"
VALIDATION_UNLOCK = ROOT / "reports" / "validation_unlock"
CRITERIA = PHASES / "validation_criteria.json"
VALIDATION_RESULT = ROOT / "reports" / "validation_result.json"

ANALYSIS_BATCHES = range(1, 769)  # structured design, batches 1-768
VALIDATION_BATCHES = range(769, 1001)  # maximin batches, locked until the criteria are committed

FACTORS = ["Tinj", "tinj", "Pinj", "Ph", "Bp", "th"]
# factor -> (low, high) of the design range, used for [-1, 1] coding
RANGES: dict[str, tuple[float, float]] = {
    "Tinj": (180.0, 240.0),
    "tinj": (0.5, 2.0),
    "Pinj": (5.0, 35.0),
    "Ph": (5.0, 35.0),
    "Bp": (15.0, 30.0),
    "th": (4.0, 6.0),
}
# expected levels of the structured design (record description: ranges and steps)
LEVELS: dict[str, list[float]] = {
    "Tinj": [180, 200, 220, 240],
    "tinj": [0.5, 1.0, 1.5, 2.0],
    "Pinj": [5, 15, 25, 35],
    "Ph": [5, 20, 35],
    "Bp": [15, 30],
    "th": [4, 6],
}
QUADRATIC = ["Tinj", "tinj", "Pinj", "Ph"]  # factors with 3+ levels get a squared term
UNITS = {"Tinj": "°C", "tinj": "s", "Pinj": "bar", "Ph": "bar", "Bp": "bar", "th": "s"}
LABEL_KO = {
    "Tinj": "사출 온도", "tinj": "사출 시간", "Pinj": "사출 압력", "Ph": "보압", "Bp": "배압", "th": "보압 시간",
}  # fmt: skip

WEIGHT_COLS = [f"P{i}_weight" for i in range(1, 6)]
CYCLE_CONST = 15.66  # cycle_time = 15.66 + tinj + th (sister record 23684263)

PART_GROSS_DEV = 0.5  # g; a part this far from its batch median is a recording error (measure.md)
ENERGY_RATIO = 3.0  # energy above RATIO x median of G batches is a recording error; cycle time varies only 17%

TARGET_WEIGHT = 5.645  # g, authors' definition (sister record 23684263)
DELTA = 0.05  # g, assumed tolerance around the target (no specification exists)
P_CONF_MIN = 0.80  # operating window threshold on probability of conformance
GRID_STEPS = 13  # grid points per factor for the design-space search
SEED = 2026
CV_FOLDS = 10
