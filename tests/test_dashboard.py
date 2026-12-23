"""Every dashboard page runs without an exception (Streamlit AppTest, no browser)."""

import pytest

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest  # noqa: E402

from doe import config  # noqa: E402

PAGES = [
    "page_overview", "page_effects", "page_validation", "page_simulator", "page_window", "page_startup", "page_spc",
]
MODEL_PAGES = {"page_effects", "page_simulator", "page_window"}


def _page(name: str) -> None:
    import sys

    sys.path.insert(0, "app")
    import dashboard

    getattr(dashboard, name)()


@pytest.mark.parametrize("name", PAGES)
def test_page_runs(name: str) -> None:
    if name in MODEL_PAGES and not config.DATASET.exists():
        pytest.skip("raw data not downloaded")
    at = AppTest.from_function(_page, args=(name,), default_timeout=300)
    at.run()
    assert not at.exception, [e.value for e in at.exception]


def test_spc_demo_flags_the_late_shift() -> None:
    at = AppTest.from_function(_page, args=("page_spc",), default_timeout=60)
    at.run()
    at.button[0].click().run()
    assert not at.exception
    banners = [m.value for m in at.markdown if "border-left" in m.value]
    assert banners and "조치 필요" in banners[0]


def test_startup_waits_for_all_three_batches() -> None:
    at = AppTest.from_function(_page, args=("page_startup",), default_timeout=60)
    at.run()
    assert any("측정값 입력 대기" in m.value for m in at.markdown)
    for i, v in [(1, 5.72), (2, 5.71), (3, 5.725)]:
        at.number_input[i].set_value(v).run()
    assert any("6.7 bar" in m.value for m in at.markdown)
