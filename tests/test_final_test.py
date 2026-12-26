import pytest

import src.final_test as final
from src.data import MATCHES_CSV


@pytest.mark.skipif(not MATCHES_CSV.exists(), reason="private dataset not available")
def test_final_test_refuses_to_run_twice(tmp_path, monkeypatch):
    done = tmp_path / "test_metrics.csv"
    done.write_text("done")
    monkeypatch.setattr(final, "DONE", done)
    monkeypatch.setattr("sys.argv", ["final_test"])
    monkeypatch.setattr(final, "predict_all", lambda *a, **k: pytest.fail("the test season was used again"))
    with pytest.raises(SystemExit, match="already been run"):
        final.main()


def test_locked_settings_cover_every_model():
    settings = final.load_settings()
    assert set(settings) == set(final.SPACES)
    assert all(set(by_features) == {"without_xg", "with_xg"} for by_features in settings.values())
