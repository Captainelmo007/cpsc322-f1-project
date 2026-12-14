"""
Programmers: Alex Nguyen and Tommy Snycerski
Class: CPSC 322
Final Project: F1 Podium Prediction
Date: 12/14/2026
Description: Unit tests for the myutils helper functions used by the random forest.
"""

import numpy as np

from mysklearn import myutils

def test_select_random_attributes():
    available = ["att0", "att1", "att2", "att3"]
    rng = np.random.default_rng(0)
    for _ in range(20):
        chosen = myutils.select_random_attributes(available, 2, rng)
        assert len(chosen) == 2
        assert len(set(chosen)) == 2
        assert set(chosen) <= set(available)

    # F >= the number of available attributes: all of them (in their original order)
    assert myutils.select_random_attributes(available, 4, rng) == available
    assert myutils.select_random_attributes(available, 10, rng) == available
    assert myutils.select_random_attributes(["att2"], 2, rng) == ["att2"]

    # the input list is not modified
    assert available == ["att0", "att1", "att2", "att3"]
