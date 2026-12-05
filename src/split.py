"""train/test split by match, then 5 folds inside train"""

import pandas as pd

CUTOFF = "2023-07-01"  # test = matches from this date on
FOLDS = 5
SEED = 2026

def splitMatches(matches):
    """test flag and fold per match. test matches are fold 0"""
    table = matches[["match_id", "match_date"]].copy()
    # sort first so the shuffle gives the same folds every time
    table = table.sort_values("match_id")
    table["test"] = pd.to_datetime(table["match_date"]) >= pd.to_datetime(CUTOFF)

    testMatches = table[table["test"] == True].copy()
    testMatches["fold"] = 0

    trainMatches = table[table["test"] == False].copy()
    trainMatches = trainMatches.sample(frac=1, random_state=SEED)
    # 1, 2, 3, 4, 5, 1, 2... so the folds are the same size
    folds = []
    for position in range(len(trainMatches)):
        folds.append(position % FOLDS + 1)
    trainMatches["fold"] = folds

    result = pd.concat([trainMatches, testMatches])
    return result[["match_id", "test", "fold"]]