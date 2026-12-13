"""Random forest (scikit-learn): which of the proposal's 9 attributes matter most?

Label: podium (finished 1st-3rd).  Data: 2003-2024 rows of data/f1_joined.csv.
Train on 2003-2018, test on 2019-2024.

Two views: (1) each attribute alone, (2) drop-column importance: retrain the forest
without one attribute and see how far the test AUC falls.
AUC = chance that a random podium finisher is scored above a random
non-finisher (0.5 = guessing, 1.0 = perfect).  Averaged over several forest seeds.
Usage: .venv/bin/python rf_importance.py
"""
import csv
import collections
from datetime import date

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score

MISSING = "\\N"
TRAIN_YEARS, TEST_YEARS = range(2003, 2019), range(2019, 2025)
FEATURES = ["grid", "qualifying_position", "constructor", "circuit", "year",
            "round", "driver_age", "home_race", "constructor_points"]
CATEGORICAL = {"constructor", "circuit"}

HOME = {  # driver nationality -> circuit countries counted as a home race
    "American": {"USA", "United States"}, "Argentinian": {"Argentina"},
    "Australian": {"Australia"}, "Austrian": {"Austria"}, "Belgian": {"Belgium"},
    "Brazilian": {"Brazil"}, "British": {"UK"}, "Canadian": {"Canada"},
    "Chinese": {"China"}, "Dutch": {"Netherlands"}, "French": {"France"},
    "German": {"Germany"}, "Hungarian": {"Hungary"}, "Indian": {"India"},
    "Italian": {"Italy"}, "Japanese": {"Japan"}, "Mexican": {"Mexico"},
    "Monegasque": {"Monaco"}, "Portuguese": {"Portugal"}, "Russian": {"Russia"},
    "Spanish": {"Spain"},
}


# ---------------------------------------------------------------- data
def build_table():
    with open("data/f1_joined.csv", newline="", encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f) if 2003 <= int(r["year"]) <= 2024]
    with open("data/constructor_standings.csv", newline="", encoding="utf-8") as f:
        standings = {(s["raceId"], s["constructorId"]): float(s["points"])
                     for s in csv.DictReader(f)}

    # previous race of the same season, for "points before this race"
    seasons = collections.defaultdict(set)
    for r in rows:
        seasons[int(r["year"])].add((int(r["round"]), r["raceId"]))
    prev = {}
    for lst in seasons.values():
        lst = sorted(lst)
        for i, (_, rid) in enumerate(lst):
            prev[rid] = lst[i - 1][1] if i else None
    max_grid = collections.defaultdict(int)
    for r in rows:
        max_grid[r["raceId"]] = max(max_grid[r["raceId"]], int(r["grid"]))

    out = []
    for r in rows:
        if r["qualifying_position"] == MISSING:
            continue  # ~30 rows from 2003 on; dropped, not imputed
        age = (date.fromisoformat(r["race_date"]) - date.fromisoformat(r["driver_dob"])).days / 365.25
        grid = int(r["grid"])
        p = prev[r["raceId"]]
        out.append({
            "race": r["raceId"], "yr": int(r["year"]),
            "podium": int(r["position"] != MISSING and int(r["position"]) <= 3),
            "grid": grid if grid > 0 else max_grid[r["raceId"]] + 1,  # pit lane = last
            "qualifying_position": int(r["qualifying_position"]),
            "constructor": r["constructor_name"], "circuit": r["circuit_name"],
            "year": int(r["year"]), "round": int(r["round"]), "driver_age": age,
            "home_race": int(r["circuit_country"] in HOME.get(r["driver_nationality"].strip(), set())),
            "constructor_points": standings.get((p, r["constructorId"]), 0.0) if p else 0.0,
        })
    return out


def encode(train, test):
    """Numeric matrices. Categoricals become integers ordered by train podium rate,
    so a single threshold split can separate 'good' from 'bad' teams/circuits."""
    prior = np.mean([r["podium"] for r in train])
    cols_tr, cols_te = [], []
    for f in FEATURES:
        if f in CATEGORICAL:
            cnt, pod = collections.Counter(), collections.Counter()
            for r in train:
                cnt[r[f]] += 1
                pod[r[f]] += r["podium"]
            order = sorted(cnt, key=lambda v: pod[v] / cnt[v])
            code = {v: i for i, v in enumerate(order)}
            mid = len(order) / 2  # unseen value -> middle of the scale
            cols_tr.append([code[r[f]] for r in train])
            cols_te.append([code.get(r[f], mid) for r in test])
        else:
            cols_tr.append([r[f] for r in train])
            cols_te.append([r[f] for r in test])
    return (np.array(cols_tr, float).T, np.array([r["podium"] for r in train]),
            np.array(cols_te, float).T, np.array([r["podium"] for r in test]))


# ---------------------------------------------------------------- metrics
def top3_hit(races, y, s, reps=20):
    """Per race pick the 3 highest scores; share that really podiumed.
    Rows are in finishing order, so ties are broken randomly to avoid leaking it."""
    rng = np.random.default_rng(0)
    groups = collections.defaultdict(list)
    for i, r in enumerate(races):
        groups[r].append(i)
    hits = 0
    for _ in range(reps):
        for ix in groups.values():
            ix = np.array(ix)
            o = np.lexsort((rng.random(len(ix)), -s[ix]))
            hits += y[ix[o[:3]]].sum()
    return hits / reps / (3 * len(groups))


SEEDS = range(5)


def evaluate(Xtr, ytr, Xte, yte, cols):
    """Train on the given attribute columns; return (mean test AUC, mean test scores)."""
    aucs, scores = [], []
    for seed in SEEDS:
        rf = RandomForestClassifier(n_estimators=300, min_samples_leaf=5, max_features="sqrt",
                                    random_state=seed, n_jobs=-1).fit(Xtr[:, cols], ytr)
        s = rf.predict_proba(Xte[:, cols])[:, 1]
        aucs.append(roc_auc_score(yte, s))
        scores.append(s)
    return np.mean(aucs), np.mean(scores, axis=0)


# ---------------------------------------------------------------- main
def main():
    data = build_table()
    train = [r for r in data if r["yr"] in TRAIN_YEARS]
    test = [r for r in data if r["yr"] in TEST_YEARS]
    Xtr, ytr, Xte, yte = encode(train, test)
    print(f"train {len(ytr)} rows (2003-2018), test {len(yte)} rows (2019-2024), "
          f"{len(SEEDS)} seeds averaged")
    print(f"podium rate: train {ytr.mean():.3f}, test {yte.mean():.3f}\n")

    all_cols = list(range(len(FEATURES)))
    base, base_scores = evaluate(Xtr, ytr, Xte, yte, all_cols)
    t3 = top3_hit([r["race"] for r in test], yte, base_scores)
    print(f"ALL 9 ATTRIBUTES: AUC {base:.3f}  (guessing = 0.500)")
    print(f"  In each race, {t3:.0%} of the model's 3 picks finished on the podium "
          f"(chance ~15%)\n")

    print("ATTRIBUTE ALONE (test AUC of a forest trained on just this attribute)")
    print(f"  {'attribute':<30}{'AUC':>7}")
    alone = sorted(((evaluate(Xtr, ytr, Xte, yte, [i])[0], FEATURES[i]) for i in all_cols),
                   reverse=True)
    for auc, name in alone:
        print(f"  {name:<30}{auc:>7.3f}")
    print()

    print("DROP-COLUMN IMPORTANCE (test AUC with the attribute removed)")
    print(f"  {'dropped':<30}{'AUC':>7}{'change':>9}")
    gq = [FEATURES.index("grid"), FEATURES.index("qualifying_position")]
    drops = [([i], FEATURES[i]) for i in all_cols] + [(gq, "grid + qualifying_position")]
    results = []
    for dropped, name in drops:
        auc, _ = evaluate(Xtr, ytr, Xte, yte, [c for c in all_cols if c not in dropped])
        results.append((auc - base, name, auc))
    for d, name, auc in sorted(results):
        print(f"  {name:<30}{auc:>7.3f}{d:>+9.3f}")
    print("\n  (more negative change = the forest needs that attribute more)")


if __name__ == "__main__":
    main()
