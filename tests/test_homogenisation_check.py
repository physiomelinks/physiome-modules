"""
The homogenisation check (physiome_modules_testing.homogenisation) on the cell pair: it passes for the derived
effective distance and fails for a wrong one, and a point outside the depletion limit is recorded, not limited.

    pytest tests/test_homogenisation_check.py
"""
import copy

import numpy as np
import pytest

from physiome_modules_testing import homogenisation, report, system as systems

POINT = {'bath_O2': 0.2, 'M': -0.0558}


@pytest.fixture
def coarse():
    system = systems.load_system('homogenisation/cell_disc_lumped')
    system.spec = copy.deepcopy(system.spec)
    return system


def test_nrmse():
    assert homogenisation.nrmse(np.array([0., 2.]), np.array([1., 3.])) == pytest.approx(0.5)


def test_only_coarse_models_have_the_check_on_their_page(coarse):
    def keys(system):
        return [t['key'] for t in report._system_tests(system)]
    assert 'system_homogenisation_test' in keys(coarse)
    assert 'system_homogenisation_test' not in keys(systems.load_system(coarse.spec['homogenisation']['fine']))


@pytest.mark.system_model
def test_wrong_effective_distance_fails(coarse, tmp_path):
    d = coarse.spec['homogenisation']['upscaling']['value_m']
    (row,) = homogenisation.compare_levels(coarse, str(tmp_path), [POINT], {'e0/d_down': 1.25 * d})
    assert row['limited'] and not row['ok'], homogenisation.describe(row)


@pytest.mark.system_model
def test_point_outside_the_depletion_limit_is_recorded_only(coarse, tmp_path):
    coarse.spec['homogenisation'].update(transient_nrmse_tol=0.0)
    (limited,) = homogenisation.compare_levels(coarse, str(tmp_path / 'inside'), [POINT])
    coarse.spec['homogenisation']['window']['max_depletion'] = 0.0
    (recorded,) = homogenisation.compare_levels(coarse, str(tmp_path / 'outside'), [POINT])
    assert limited['limited'] and not limited['ok']
    assert not recorded['limited'] and recorded['ok'] and recorded['transient'] == limited['transient']


@pytest.mark.system_model
def test_a_run_does_not_depend_on_the_one_before(coarse, tmp_path):
    model = homogenisation.Model(coarse, 0.05, 1e-4, str(tmp_path))
    first = {'bath/C_P_init': 0.2, 'c*/M': -0.0558}
    model.run(first)
    course = model('c0/C_P')
    model.run({'bath/C_P_init': 0.02, 'c*/M': -0.15})
    assert model('bath/C_P')[-1] == pytest.approx(0.02) and model('c0/C_P')[-1] < 0.1 * course[-1]
    model.run(first)
    np.testing.assert_allclose(model('c0/C_P'), course, rtol=1e-12, atol=1e-15)
    with pytest.raises(KeyError, match='c0/no_such'):
        model.run({'c0/no_such': 1})
    with pytest.raises(KeyError, match='x\\*/J'):
        homogenisation.read({'sum_matching': 'x*/J'}, model)
