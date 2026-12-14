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

def test_bin_position():
    # default bins: front row positions on their own, then wider groups
    assert [myutils.bin_position(p) for p in [1, 2, 3, 4, 6, 7, 10, 11, 24]] == \
        ["1", "2", "3", "4-6", "4-6", "7-10", "7-10", "11+", "11+"]
    # coarse bins: podium positions vs. the rest
    assert [myutils.bin_position(p, "coarse") for p in [1, 3, 4, 20]] == ["1-3", "1-3", "4+", "4+"]
    # no binning: every position is its own value (zero padded so they sort correctly)
    assert [myutils.bin_position(p, "none") for p in [1, 9, 10, 22]] == ["01", "09", "10", "22"]

def test_bin_constructor_standing():
    assert [myutils.bin_constructor_standing(s) for s in [1, 2, 3, 4, 5, 6, 11]] == \
        ["1", "2", "3", "4-5", "4-5", "6+", "6+"]

def test_bin_driver_age():
    assert [myutils.bin_driver_age(a) for a in [19.5, 24.99, 25.0, 29.9, 30.0, 34.9, 35.0, 42.1]] == \
        ["<25", "<25", "25-29", "25-29", "30-34", "30-34", "35+", "35+"]

def test_bin_year():
    # F1 regulation eras
    assert [myutils.bin_year(y) for y in [2003, 2008, 2009, 2013, 2014, 2021, 2022, 2024]] == \
        ["2003-2008", "2003-2008", "2009-2013", "2009-2013", "2014-2021", "2014-2021",
         "2022-2024", "2022-2024"]

def test_bin_round():
    assert [myutils.bin_round(r) for r in [1, 6, 7, 12, 13, 18, 19, 24]] == \
        ["1-6", "1-6", "7-12", "7-12", "13-18", "13-18", "19+", "19+"]

def test_information_gain():
    # interview dataset attribute "level" (traced in class): H = 0.940, E_new = 0.694
    X = [["Senior"], ["Senior"], ["Mid"], ["Junior"], ["Junior"], ["Junior"], ["Mid"],
         ["Senior"], ["Senior"], ["Junior"], ["Senior"], ["Mid"], ["Mid"], ["Junior"]]
    y = ["False", "False", "True", "True", "True", "False", "True",
         "False", "True", "True", "True", "True", "True", "False"]
    assert np.isclose(myutils.information_gain(X, y, 0), 0.940 - 0.694, atol=1e-3)
    # an attribute with one value gives no information
    assert np.isclose(myutils.information_gain([["a"]] * 14, y, 0), 0.0)
