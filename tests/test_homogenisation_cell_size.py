"""
Large cells: the use of glucose in a disc cell meshed into rings (cell_disc_fv), over the cell's size, against a
well-mixed cell whose rate at the membrane's concentration C_s is multiplied by a cylinder's effectiveness factor,

    eta = 2 I1(phi)/(phi I0(phi)),    phi = R q(C_s)/sqrt(2 D int_0^C_s q dC)    (the general modulus).

    pytest tests/test_homogenisation_cell_size.py
"""
import json

import numpy as np
import pytest
from scipy.special import ive

from physiome_modules_testing import homogenisation, system as systems

D = 6.7e-10                 # m2/s, glucose in water at 25 C (Longsworth 1953)
K = 0.1                     # mM, the fermenter cell's K for glucose
V = 0.0721*(K + 0.002)/0.002   # mM/s: the fermenter cell at rest uses 0.0721 mM/s at 0.002 mM
RADII = (1e-6, 2e-6, 5e-6, 1e-5, 2e-5)      # m
LIMITS = {0.002: 0.01, 0.1: 0.06, 2.0: 0.07}    # membrane concentration (mM): largest relative error


def rate(c):
    return V*c/(K + c)


def effectiveness(radius, c_s):
    integral = V*(c_s - K*np.log(1 + c_s/K))
    phi = radius*rate(c_s)/np.sqrt(2*D*integral)
    return 2*ive(1, phi)/(phi*ive(0, phi))


@pytest.fixture(scope='module')
def rings(tmp_path_factory):
    '''use(radius, c_s): the cell's mean rate of use (mM/s) at steady state, from the ring model.'''
    system = systems.load_system('homogenisation/cell_disc_fv')
    with open(system.parameters_path) as f:
        mesh = {instance: {name: p['value'] for name, p in values.items()}
                for instance, values in json.load(f).items() if isinstance(values, dict)}
    cells = [n for n in mesh if n.startswith('c')]
    built_radius = 2*sum(mesh[n]['V_P'] for n in cells)/mesh['e0']['A_f']    # pi R^2 h over 2 pi R h
    settle = 5*max(RADII)**2/D
    model = homogenisation.Model(system, settle, settle/20, str(tmp_path_factory.mktemp('rings')))

    def use(radius, c_s):
        scale = radius/built_radius     # the depth stays, so volumes grow with R^2 and faces with R
        values = {'global/sigma_diff': D, 'bath/C_P_init': c_s, 'c*/M': -V, 'c*/C50': K}
        values.update({f'{n}/V_P': mesh[n]['V_P']*scale**2 for n in cells})
        values.update({f'{n}/{name}': mesh[n][name]*scale for n in mesh if n[0] in 'ef'
                       for name in ('A_f', 'd_up', 'd_down')})
        model.run(values)
        flow = model('e0/J')
        assert flow[-1] == pytest.approx(flow[-2], rel=1e-6), 'not at steady state'
        return flow[-1]/sum(values[f'{n}/V_P'] for n in cells)
    return use


@pytest.mark.system_model
@pytest.mark.parametrize('c_s', LIMITS)
def test_effectiveness_factor_with_the_general_modulus(rings, c_s):
    exact = np.array([rings(radius, c_s) for radius in RADII])
    lumped = np.array([rate(c_s)*effectiveness(radius, c_s) for radius in RADII])
    np.testing.assert_allclose(lumped, exact, rtol=LIMITS[c_s])
