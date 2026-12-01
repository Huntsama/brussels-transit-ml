import importlib.util
import json
import sys
from pathlib import Path

import pandas as pd
import pytest

spec = importlib.util.spec_from_file_location(
    "record_history", Path(__file__).resolve().parents[1] / "tasks" / "transit_delay" / "record_history.py")
rh = importlib.util.module_from_spec(spec)
spec.loader.exec_module(rh)

META = {"snapshot_id": "x", "first_hour_utc": "2026-10-09 22:00:00", "last_hour_utc": "2026-11-15 15:00:00", "input_rows": 10}


MEAN, MEDIAN, ZERO, PREV = rh.RULES


def frames(lgbm_week1, mean_rule=1.0, median_rule=1.1):
    rules = {MEAN: mean_rule, MEDIAN: median_rule, ZERO: 1.2, PREV: 1.3}
    metrics = pd.Series({rh.MODEL: 0.9, **rules})
    rows = []
    for fold, lg in [(1, lgbm_week1), (2, 0.88)]:
        rows += [{"fold": fold, "model": rh.MODEL, "mae": lg}] + [{"fold": fold, "model": k, "mae": v}
                                                                  for k, v in rules.items()]
    return metrics, pd.DataFrame(rows)


def test_gain_against_best_rule():
    r = rh.summarise(*frames(0.9), META)
    assert r["gain_pct"] == 10.0 and r["newest_week_gain_pct"] == 10.0
    assert r["backtest_folds"] == 2 and r["backtest_lgbm_mean"] == 0.89


def test_newest_week_is_fold_1():
    r = rh.summarise(*frames(0.99), META)
    assert r["newest_week_gain_pct"] == 1.0  # fold 1 = newest week; this is what the gate checks


def test_median_rule_counts_when_it_is_better():
    r = rh.summarise(*frames(0.9, mean_rule=1.1, median_rule=1.0), META)
    assert r["best_rule_mae"] == 1.0 and r["newest_week_gain_pct"] == 10.0


def test_outputs_without_the_median_rule_still_summarise():
    metrics, bt = frames(0.9)
    r = rh.summarise(metrics.drop(MEDIAN), bt[bt.model != MEDIAN], META)
    assert r["best_rule_mae"] == 1.0


def run_main(tmp_path, monkeypatch, lgbm_week1):
    metrics, bt = frames(lgbm_week1)
    (tmp_path / "data" / "transit_delay").mkdir(parents=True)
    (tmp_path / "data" / "transit_delay" / "features.meta.json").write_text(json.dumps(META))
    metrics.rename("mae_min").to_csv(tmp_path / "metrics.csv")
    bt.to_csv(tmp_path / "backtest.csv", index=False)
    monkeypatch.setattr(rh, "OUT", tmp_path)
    monkeypatch.setattr(rh, "ROOT", tmp_path)
    monkeypatch.setattr(sys, "argv", ["record_history.py", "--min-gain", "3"])
    rh.main()


def test_failed_gate_leaves_history_alone(tmp_path, monkeypatch):
    with pytest.raises(SystemExit):
        run_main(tmp_path, monkeypatch, 0.99)  # 1% better: below the 3% gate
    assert not (tmp_path / "history.csv").exists()


def test_passed_gate_appends_one_row(tmp_path, monkeypatch):
    run_main(tmp_path, monkeypatch, 0.9)
    assert len(pd.read_csv(tmp_path / "history.csv")) == 1
