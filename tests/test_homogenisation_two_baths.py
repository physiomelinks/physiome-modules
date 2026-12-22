"""
The patch of cells between two baths (tools/build_homogenisation_examples.py): sharing its exposed faces between
the baths changes neither their area nor, with both baths alike, the exchange; and the groups that stand for the
patch share out its cells, with no conductance below zero, and follow it.

    pytest tests/test_homogenisation_two_baths.py
"""
import collections
import os
import sys

import numpy as np
import pytest

from physiome_modules_testing import homogenisation, system as systems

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


def test_groups_share_out_the_cells():
    fine = build.square_cells_two_baths()
    groups = build.group_cells(fine, build.N_GROUPS)
    assert len(groups) == build.N_GROUPS
    assert sorted(np.concatenate(groups)) == list(range(build.N_SIDE ** 2))
    links, to_bath = build.fit_groups(fine, groups)
    assert min(links.values()) >= 0 and to_bath.min() >= 0
    cells, _, _ = build.square_groups_two_baths()
    assert sum(c['V'] for c in cells.values()) == pytest.approx(sum(c['V'] for c in fine[0].values()))


@pytest.mark.parametrize('bath', [(0.0, 0.0), (1.0, 0.0), (0.0, 1.0)])
def test_groups_carry_the_cells_steady_flows(bath):
    '''Uniform uptake: the mean level, and the flow in from each bath, within 1% of the total uptake.'''
    def steady(mesh):
        V, K, G = build.network(*mesh)
        level = np.asarray(bath) * V.sum() / 1e-3   # a side difference that drives flows as large as the uptake
        c = np.linalg.solve(K, G @ level - V)
        return V @ c / V.sum(), (G * (level - c[:, None])).sum(0) / V.sum()
    (fine_mean, fine_flow), (mean, flow) = steady(build.square_cells_two_baths()), steady(build.square_groups_two_baths())
    assert flow.sum() == pytest.approx(1)
    assert mean == pytest.approx(fine_mean, rel=0.01)
    assert flow == pytest.approx(fine_flow, abs=0.01)


@pytest.mark.system_model
def test_wrong_conductance_fails(tmp_path):
    coarse = systems.load_system('homogenisation/tissue_square_groups_two_baths')
    point = {'left_O2': 0.2, 'right_O2': 0.02, 'M': -0.0558}
    (row,) = homogenisation.compare_levels(coarse, str(tmp_path), [point], {'e*/d_down': 1.25 * build.L_CELL / 2})
    assert not row['ok'], homogenisation.describe(row)
