import pandas as pd
import pytest

from doe import config, io

needs_data = pytest.mark.skipif(not config.DATASET.exists(), reason="raw data not downloaded")


@needs_data
def test_md5_matches_record() -> None:
    assert io.md5() == config.DATASET_MD5


@needs_data
def test_default_load_is_analysis_only() -> None:
    frame = io.load()
    assert frame["batch"].min() == 1
    assert frame["batch"].max() == 768
    assert len(frame) == 768


@needs_data
def test_validation_locked_without_unlock_file() -> None:
    if config.VALIDATION_UNLOCK.exists():
        pytest.skip("validation already unlocked")
    with pytest.raises(io.ValidationLockedError):
        io.load("validation")
    with pytest.raises(io.ValidationLockedError):
        io.load("all")


def test_add_derived_weight_stats() -> None:
    frame = pd.DataFrame(
        {
            "label_viability": ["G", "R"],
            "P1_weight": [5.0, None],
            "P2_weight": [5.2, None],
            "P3_weight": [5.4, None],
            "P4_weight": [None, None],
            "P5_weight": [None, None],
        }
    )
    out = io.add_derived(frame)
    assert out.loc[0, "n_parts"] == 3
    assert out.loc[0, "w_mean"] == pytest.approx(5.2)
    assert out.loc[0, "w_sd"] == pytest.approx(0.2)
    assert pd.isna(out.loc[1, "ln_s"])
    assert list(out["is_G"]) == [1, 0]
