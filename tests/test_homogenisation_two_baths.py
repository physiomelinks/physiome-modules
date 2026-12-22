"""
The patch of cells between two baths (tools/build_homogenisation_examples.py): sharing its exposed faces between
the baths changes neither their area nor, with both baths alike, the exchange.

    pytest tests/test_homogenisation_two_baths.py
"""
import collections
import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'tools'))
import build_homogenisation_examples as build  # noqa: E402


def test_faces_shared_between_the_baths():
    _, _, one = build.square_cells()
    _, _, two = build.square_cells_two_baths()
    conductance = collections.Counter()
    by_bath = collections.Counter()
    for name, area, d, bath in two:
        assert area > 0
        conductance[name] += area / d
        by_bath[bath] += area
    assert conductance == pytest.approx({name: area / d for name, area, d in one})
    assert by_bath['bath_left'] == pytest.approx(by_bath['bath_right'])

    share = {name: area for name, area, d, bath in two if bath == 'bath_left'}
    assert share['c0_3'] > share['c7_3']   # the left column sees mostly the left bath
