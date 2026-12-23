import itertools

import numpy as np
import pandas as pd
import pytest

from doe import config, design, io


def _synthetic_full_factorial() -> pd.DataFrame:
    rows = list(itertools.product(*[config.LEVELS[f] for f in config.FACTORS]))
    return pd.DataFrame(rows, columns=config.FACTORS)


def test_synthetic_design_is_768_full_factorial() -> None:
    frame = _synthetic_full_factorial()
    assert len(frame) == 768
    assert design.is_full_factorial(frame)
    assert not design.is_full_factorial(frame.iloc[:-1])


def test_coding_maps_range_to_unit_interval() -> None:
    coded = design.code(_synthetic_full_factorial())
    assert coded.min().tolist() == [-1.0] * 6
    assert coded.max().tolist() == [1.0] * 6
    back = design.decode(coded)
    assert np.allclose(back["Tinj"].unique(), [180, 200, 220, 240])


def test_rsm_terms_count() -> None:
    terms = design.rsm_terms()
    assert len(terms) == 6 + 4 + 15


def test_features_products() -> None:
    coded = pd.DataFrame({f: [0.5] for f in config.FACTORS})
    X = design.features(coded, ["Tinj", "Tinj^2", "Tinj:tinj"])
    assert X.iloc[0].tolist() == pytest.approx([0.5, 0.25, 0.25])


@pytest.mark.skipif(not config.DATASET.exists(), reason="raw data not downloaded")
def test_real_analysis_batches_form_full_factorial() -> None:
    assert design.is_full_factorial(io.load())
