"""The final test on 2025/26, meant to be run once with locked settings.

Every model is trained on 2018/19 to 2024/25 with the settings in results/final_settings.json
and predicts 2025/26. Main result, chosen beforehand: the change in log loss with xG, averaged
over the five models.

    python -m src.final_test --lock       # save the tuned settings; do this first
    python -m src.final_test --rehearse   # same code on 2024/25, prints only
    python -m src.final_test              # the real test
"""

import argparse
import ast
import json

import joblib
import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from src.build_dataset import load_table
from src.data import TEST_SEASON, TRAIN_SEASONS, VALIDATION_SEASON
from src.evaluate import RESULTS_DIR, compare, effect, load_predictions, report
from src.models import SEEDED, SPACES
from src.train import FEATURE_SETS, PREDICTIONS, PROBABILITIES, ROOT, SEEDS, predict

SETTINGS_JSON = RESULTS_DIR / "final_settings.json"
DONE = RESULTS_DIR / "test_metrics.csv"


def lock_settings():
    if SETTINGS_JSON.exists():
        raise SystemExit(f"{SETTINGS_JSON} exists: the settings are already locked")
    locked = {}
    for name in SPACES:
        table = pd.read_csv(RESULTS_DIR / f"tuning_{name}.csv")  # sorted, best first
        locked[name] = {f: ast.literal_eval(table[table["features"] == f]["setting"].iloc[0])
                        for f in FEATURE_SETS}
    SETTINGS_JSON.write_text(json.dumps(locked, indent=2) + "\n")
    print(SETTINGS_JSON.read_text())


def load_settings():
    locked = json.loads(SETTINGS_JSON.read_text())
    for by_features in locked.values():
        for setting in by_features.values():
            setting["windows"] = tuple(setting["windows"])
    return locked


def predict_all(settings, train, test, seeds=SEEDS):
    jobs = [(name, features, seed) for name in settings for features in FEATURE_SETS
            for seed in (seeds if name in SEEDED else [0])]
    results = Parallel(n_jobs=3)(
        delayed(predict)(name, settings[name][features], FEATURE_SETS[features], train, test, seed)
        for name, features, seed in jobs)
    predictions = {name: {} for name in settings}
    for (name, features, seed), result in zip(jobs, results):
        predictions[name][features, seed] = result
    return predictions


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--lock", action="store_true")
    parser.add_argument("--rehearse", action="store_true")
    args = parser.parse_args()
    if args.lock:
        return lock_settings()

    table, settings = load_table(), load_settings()
    if args.rehearse:
        train = table[table["season"].isin(TRAIN_SEASONS)]
        test = table[table["season"] == VALIDATION_SEASON]
        runs = predict_all(settings, train, test, seeds=range(2))
        probs = {name: {key: p for key, (_, p) in by_run.items()} for name, by_run in runs.items()}
        saved = {name: load_predictions(name) for name in SPACES}
        gap = max(np.abs(probs[n][key] - saved[n][key]).max() for n in probs for key in probs[n])
        compare(train, test, probs)
        print(f"Rehearsal on 2024/25: largest difference from the saved predictions {gap:.2e}")
        return

    if DONE.exists():
        raise SystemExit(f"{DONE} exists: the final test has already been run")
    train = table[table["season"] < TEST_SEASON]
    test = table[table["season"] == TEST_SEASON]
    runs = predict_all(settings, train, test)
    probs = {name: {key: p for key, (_, p) in by_run.items()} for name, by_run in runs.items()}
    frames = [pd.DataFrame(p, columns=PROBABILITIES, index=test.index).assign(model=n, features=f, seed=s)
              for n, by_run in probs.items() for (f, s), p in by_run.items()]
    pd.concat(frames).rename_axis("row").to_csv(PREDICTIONS / "test.csv")
    for name, by_run in runs.items():
        for (features, seed), (model, _) in by_run.items():
            if seed == 0:
                joblib.dump(model, ROOT / "models" / f"final_{name}_{features}.pkl")

    metrics, effects, matrices, changes = compare(train, test, probs)
    report(f"FINAL TEST 2025/26, {len(test)} matches (trained on {len(train)})", metrics, effects, matrices, "test")

    # 2024/25 was not used to choose settings either, so the two seasons can be pooled
    validation = table[table["season"] == VALIDATION_SEASON]
    earlier = compare(table[table["season"].isin(TRAIN_SEASONS)], validation,
                      {n: load_predictions(n) for n in SPACES})[3]
    both = effect(np.concatenate([earlier.mean(axis=0), changes.mean(axis=0)]))
    print(f"\n2024/25 and 2025/26 together, average of all models: {both['log_loss_change_with_xg']:+.4f} "
          f"(95% {both['low_95']:+.4f} to {both['high_95']:+.4f})")


if __name__ == "__main__":
    main()
