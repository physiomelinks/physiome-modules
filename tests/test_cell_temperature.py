"""
Temperature in AdaptOrDeity's fermenter (cell/generic_adaptive_cell fermenter): every rate of the cell is multiplied by
one factor, f_T = exp(Ea_rate/R (1/T_ref_rate - 1/T)), 1 at 20 C.

    pytest tests/test_cell_temperature.py --include-unreviewed

One factor on every rate only changes how fast the cell runs through its states. So at one temperature (the same Nernst
potentials and equilibrium constants) a cell with the factor reaches at time t/f_T exactly the state a cell without it
(Ea_rate = 0) reaches at t: a rate that misses the factor breaks this. The flagellar motor, driven by its torque and not
by f_T, is off in these runs, and nothing attacks or irradiates the cell. A cell at its own temperature must also keep its
ATP, spend it in proportion to f_T, and conserve charge, adenine and phosphate from 0 to 40 C.
"""
import numpy as np
import pytest

from test_expression_regulation import _glucose, _phases, fermenter  # noqa: F401

pytestmark = pytest.mark.module_vv

POOLS = ['proteome', 'Glyc', 'H_ATPase', 'NhaA', 'KefC', 'Trk', 'NCX', 'Glf', 'LacT', 'Flagellum', 'Hydrolase', 'PTS',
         'ABC', 'GalP']
STATES = (['mod/membrane/V', 'mod/Na_K/Nai', 'mod/Na_K/Ki', 'mod/Ca/Cai', 'mod/Ca/B_Cai', 'mod/H/H_i']
          + [f'mod/cytosol/C_{s}' for s in ('glc', 'G6P', 'lac', 'ATP', 'ADP', 'Pi', 'glyc')]
          + [f'mod/pool_{p}/m' for p in POOLS]
          + ['mod/protein/N_aa', 'mod/ribosomes/n_ribo', 'mod/bio/P_growth']
          + [f'mod/bio/D_{d}' for d in ('phys', 'rad', 'ribo', 'energy')])
EA = 69000.0


def f_T(cm, t_k):
    return np.exp(EA / cm.nominal['R'] * (1 / 293.15 - 1 / t_k))


def _share(cm, pool, factor):
    key = f's_target_mod__pool_{pool}'
    return {key: cm.nominal[key] * factor}


def _scenarios(cm):
    new_carriers = {f's_target_mod__pool_{p}': 0.02 for p in ('PTS', 'ABC', 'GalP')}
    damaged = {f'D_{d}_init_mod__bio': 0.1 for d in ('phys', 'rad', 'ribo', 'energy')}
    return {
        # every synthesis at once: stores, matrix, growth, new carriers, proteins built and removed, all damage repaired
        'feast': (3600.0, {**_glucose(5.0), 'store_alloc_mod__cytosol': 1.0, 'mx_alloc_mod__cytosol': 1.0,
                           'growth_level_mod__bio': 1.0, **_share(cm, 'H_ATPase', 1.5), **_share(cm, 'Glf', 0.5),
                           **new_carriers, **damaged}),
        # no food: ATP runs out, the gradients leak away, upkeep goes unpaid and damage builds up
        'famine': (4 * 3600.0, _glucose(0.0)),
    }


@pytest.mark.parametrize('scenario', ['feast', 'famine'])
@pytest.mark.parametrize('t_k', [278.15, 310.15])
def test_every_rate_carries_the_factor(fermenter, scenario, t_k):  # noqa: F811
    duration, params = _scenarios(fermenter)[scenario]
    params = {**params, 'T': t_k, 'a_motor_mod__i_flagellum': 0.0}
    f = f_T(fermenter, t_k)
    dt = duration / 60 * (1 - 1e-9)   # a hair short, so the run always has 60 intervals (duration/dt is floored)
    t_plain, plain = _phases(fermenter, [(duration, {**params, 'Ea_rate': 0.0})], STATES, dt=dt)[0]
    t_scaled, scaled = _phases(fermenter, [(duration / f, {**params, 'Ea_rate': EA})], STATES, dt=dt / f)[0]
    np.testing.assert_allclose(t_scaled * f, t_plain, rtol=1e-9)
    still = [s for s in STATES if np.ptp(plain[s]) == 0 and np.ptp(scaled[s]) == 0]
    errors = {s: np.max(np.abs(plain[s] - scaled[s])) / max(np.max(np.abs(plain[s])), 1e-30)
              for s in STATES if s not in still}
    print(scenario, t_k, f, 'worst', sorted(errors.items(), key=lambda e: -e[1])[:4], 'still', still)
    assert max(errors.values()) < 1e-5, errors


@pytest.mark.parametrize('t_c', [0.0, 10.0, 20.0, 30.0, 40.0])
def test_a_resting_cell_spends_atp_in_proportion_to_the_factor(fermenter, t_c):  # noqa: F811
    t_k = 273.15 + t_c
    f = f_T(fermenter, t_k)
    outs = ['mod/cytosol/C_ATP', 'mod/cytosol/C_ADP', 'mod/cytosol/C_Pi', 'mod/cytosol/C_G6P', 'mod/cytosol/P_diss',
            'mod/cytosol/J_ATP_turnover']
    _, r = _phases(fermenter, [(86400.0, {'T': t_k, 'a_motor_mod__i_flagellum': 0.0})], outs, dt=600.0)[0]
    atp, adp, pi, g6p = (r[f'mod/cytosol/C_{s}'] for s in ('ATP', 'ADP', 'Pi', 'G6P'))
    rest = _phases(fermenter, [(60.0, {'a_motor_mod__i_flagellum': 0.0})], outs)[0][1]['mod/cytosol/J_ATP_turnover'][0]
    print(t_c, f, 'ATP', atp[-1], 'use/f', r['mod/cytosol/J_ATP_turnover'][-1] / rest / f)
    assert abs(atp[-1] - fermenter.nominal['C_ATP_init_mod__cytosol']) < 1.0
    assert r['mod/cytosol/J_ATP_turnover'][-1] / rest == pytest.approx(f, rel=0.05)
    assert np.ptp(atp + adp) <= 1e-9 * (atp + adp)[0] and np.ptp(atp + pi + g6p) <= 1e-9 * (atp + pi + g6p)[0]
    assert np.all(r['mod/cytosol/P_diss'] >= 0)
