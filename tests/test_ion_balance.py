"""
Ion balances of the cell modules.

- A compartment's ion pool (an ion_concentrations version, e.g. the SN soma's Nai and Ki) gets its rate from the summed
  fluxes of the channels connected through its multi_port "sum" ports (Na_flux, K_flux). In every system model, each
  module of the compartment (the modules connected to its membrane) that exports such a flux is connected to the pool,
  so no channel moves charge without moving ions (Nav1.6's j_Na1_6 was once left out of the SN soma's dNai/dt). A
  compartment with no pool for an ion (the SN varicosity holds Nai fixed) is not checked for that ion.
- In a CellML component that integrates Nai itself (the monolithic versions), every Na flux it computes is in dNai/dt.
- Every Ca Nernst potential has valence 2: E_Ca = RT/(2F) ln(Cao/Cai).
"""
import collections
import glob
import json
import os
import xml.etree.ElementTree as ET

import pytest

from physiome_modules_testing import library
from physiome_modules_testing import system as systems

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MATHML = '{http://www.w3.org/1998/Math/MathML}'
FLUX_PORTS = ('Na_flux', 'K_flux')


def _sums(port):
    return str(port.get('multi_port')).lower() == 'sum'


def unsummed_fluxes(rows, ports_of):
    """[(instance, port type)] of each flux the instance exports but its compartment's pool for that ion does not sum.
    rows: a module array; ports_of(row): {port_type: port} of the row's general ports, None for a module outside the
    library."""
    ports = {r['name']: ports_of(r) or {} for r in rows}
    linked = collections.defaultdict(set)
    for r in rows:
        for other in r.get('inp_instances', []) + r.get('out_instances', []):
            linked[r['name']].add(other)
            linked[other].add(r['name'])
    membranes = {r['name'] for r in rows if r['module_type'] == 'membrane_potential'}
    out = []
    for m in sorted(membranes):
        compartment = linked[m]
        for pt in FLUX_PORTS:
            pools = [n for n in compartment if pt in ports[n] and _sums(ports[n][pt])]
            if not pools:
                continue
            out += [(n, pt) for n in sorted(compartment)
                    if pt in ports[n] and not _sums(ports[n][pt]) and not any(n in linked[p] for p in pools)]
    return out


def _ports_of(row):
    try:
        entry = library.load_version(row['module_type'], row['module_subtype']).config
    except FileNotFoundError:          # a module of the system model's own, not the library's
        return None
    return {p['port_type']: p for p in entry.get('general_ports', [])}


def _module_arrays():
    return sorted(p for s in systems.system_models() for p in glob.glob(os.path.join(s.dir, '*_module_array.json')))


@pytest.mark.parametrize('path', _module_arrays(), ids=lambda p: os.path.relpath(p, ROOT))
def test_every_ion_flux_reaches_its_compartments_pool(path):
    with open(path) as f:
        rows = json.load(f)
    assert unsummed_fluxes(rows, _ports_of) == []


def test_a_channel_left_out_of_the_pool_is_found():
    path = os.path.join(systems.system_dir(), 'cellular', 'SN_simple_flat', 'SN_simple_flat_module_array.json')
    with open(path) as f:
        rows = json.load(f)
    row = {r['name']: r for r in rows}
    row['SN_soma_Na_K']['out_instances'].remove('SN_soma_i_Na1_6')
    row['SN_soma_i_Na1_6']['inp_instances'].remove('SN_soma_Na_K')
    assert unsummed_fluxes(rows, _ports_of) == [('SN_soma_i_Na1_6', 'Na_flux')]


# ---- equations of the CellML files --------------------------------------------------------------------------------

def _cellml_files():
    return sorted(glob.glob(os.path.join(ROOT, 'modules', '**', '*_modules.cellml'), recursive=True))


def _components():
    for path in _cellml_files():
        for comp in ET.parse(path).getroot().iter():
            if comp.tag.endswith('}component'):
                yield os.path.relpath(path, ROOT), comp


def _equations(comp):
    for eq in comp.iter(f'{MATHML}apply'):
        children = list(eq)
        if len(children) == 3 and children[0].tag == f'{MATHML}eq':
            yield children[1], children[2]


def _names(e):
    return {(ci.text or '').strip() for ci in e.iter(f'{MATHML}ci')}


def _rate_of(comp, state):
    for lhs, rhs in _equations(comp):
        if lhs.tag == f'{MATHML}apply' and lhs[0].tag == f'{MATHML}diff' and \
                (lhs.find(f'{MATHML}ci').text or '').strip() == state:
            return rhs
    return None


def _na_balances():
    return [(path, comp) for path, comp in _components() if _rate_of(comp, 'Nai') is not None]


def _na_fluxes(comp):
    """The Na fluxes (mol/s) a component computes: j_<...>Na or j_<...>Na1_6."""
    return {v.get('name') for v in comp if v.tag.endswith('}variable') and v.get('units') == 'mol_per_s'
            and (v.get('name') or '').startswith('j_') and (v.get('name') or '').endswith(('Na', 'Na1_6'))}


@pytest.mark.parametrize('path,comp', _na_balances(), ids=lambda x: x.get('name') if hasattr(x, 'get') else x)
def test_every_na_flux_of_a_component_enters_its_na_balance(path, comp):
    missing = _na_fluxes(comp) - _names(_rate_of(comp, 'Nai'))
    assert not missing, f'{path} {comp.get("name")}: Na fluxes computed but not in dNai/dt: {sorted(missing)}'


def test_the_sympathetic_soma_balances_nav1_6():
    """The monolithic SN soma computes j_Na1_6, so the test above checks it."""
    soma = [comp for path, comp in _na_balances() if 'soma/versions/sympathetic_monolithic_v01' in path]
    assert len(soma) == 1 and 'j_Na1_6' in _na_fluxes(soma[0])


def _ca_nernst():
    return [(path, comp.get('name'), rhs) for path, comp in _components() for lhs, rhs in _equations(comp)
            if lhs.tag == f'{MATHML}ci' and (lhs.text or '').strip() == 'E_Ca']


@pytest.mark.parametrize('path,component,rhs', _ca_nernst(), ids=lambda x: x if isinstance(x, str) else '')
def test_the_ca_nernst_potential_has_valence_two(path, component, rhs):
    """E_Ca = RT/(zF) ln(Cao/Cai) with z = 2: the expression carries a factor 2 (or 0.5)."""
    numbers = {float(cn.text) for cn in rhs.iter(f'{MATHML}cn') if (cn.text or '').strip().replace('.', '', 1).isdigit()}
    assert numbers & {2.0, 0.5}, f'{path} {component}: E_Ca has no valence factor (numbers {sorted(numbers)})'


def test_every_ca_nernst_potential_is_checked():
    """The library versions that define E_Ca, so a change that stops the search finding them fails."""
    paths = {p for p, _, _ in _ca_nernst()}
    assert any('Ca_handling/versions/SN_varicosity_Argus2026_v01' in p for p in paths)
    assert any('reversal_potentials/versions/cardiomyocyte_Paci2013_v01' in p for p in paths)
