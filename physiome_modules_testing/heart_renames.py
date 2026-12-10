"""How circulatory_autogen's flat heart (one module whose global constants name every chamber and valve)
maps onto this library's heart supermodule (submodules clock, ra, rv, la, lv, trv, puv, miv, aov).

tools/import_systems.py uses these maps to split circulatory_autogen's system models. section() writes
them as modules/renames.json's "heart_parameters" section (release.renames_document), for libcuflynx's
`cuflynx-upgrade heart`:

- "heart_versions": each flat heart version (named as after `cuflynx-upgrade module-names`) -> the split
  heart version that replaces it, and any instance it adds (heart vp_wCont_ASD: the asd_shunt resistor,
  from the la submodule to the ra submodule), and the split version's parameterisation it takes where
  that is not the default (heart vp_LVprop: LVprop, whose derivations compute the "derived" parameters
  in the model). A flat version not listed has no split version.
- "parameters": each flat heart global constant, and each control input left unconnected
  (CONTROL_PORTS), -> the parameters it becomes, under the heart's own
  instance ({"submodule", "param"}) or another instance ({"instance", "param"}), each value times "factor".
- "derived": parameters a flat version computes from another (heart vp_LVprop's right heart and atria
  from the left ventricle), with the formula; they apply to the versions in "heart_versions" only. A
  libcuflynx that reads "parameterisation" leaves them to that parameterisation's derivations; an
  older one writes them as plain values.
- "outputs": each flat heart variable -> the variable it becomes ("new" null: no single variable).
The global constants rho, T, T_min and l_eff stay global.
"""
import json
import os

SECTION_VERSION = 1
CHAMBERS = ('ra', 'rv', 'la', 'lv')
VALVES = ('trv', 'puv', 'miv', 'aov')
SHARED_GLOBALS = ('rho', 'T', 'T_min', 'l_eff')
CLOCK = 'clock'             # the supermodule's cardiac_clock submodule (heart_clock in the written-out heart)

# flat heart version -> split heart version
HEART_VERSIONS = {
    ('heart', 'vp'): 'Argus2026_v01',
    ('heart', 'vp_LVprop'): 'Argus2026_v01',
    ('heart', 'vp_wCont'): 'controlled_Argus2026_v01',
    ('heart', 'vp_wCont_ASD'): 'controlled_Argus2026_v01',
    ('heart', 'vp_wCont_nonstiff'): 'nonstiff_Argus2026_v01',
}
ASD_SHUNT = {'name': 'asd_shunt', 'module_type': 'resistor', 'module_subtype': 'pp',
             'from_submodule': 'la', 'to_submodule': 'ra'}
ADDED_INSTANCES = {('heart', 'vp_wCont_ASD'): [ASD_SHUNT]}
# flat heart version -> the split version's parameterisation it takes, when not the default
PARAMETERISATIONS = {('heart', 'vp_LVprop'): 'LVprop'}

# flat heart global constant -> (instances, parameter) after the split; instances are submodules,
# or asd_shunt
HEART_PARAM_TARGETS = {}
for _c in CHAMBERS:
    HEART_PARAM_TARGETS.update({f'E_{_c}_A': (_c, 'E_A'), f'E_{_c}_B': (_c, 'E_B'), f'q_{_c}_us': (_c, 'q_us'),
                                f'q_{_c}_init': (_c, 'q_init'), f'q_{_c}_0': (_c, 'q_us')})
HEART_PARAM_TARGETS.update({'T_ac': ('ra la', 'T_c'), 'T_ar': ('ra la', 'T_r'), 't_astart': ('ra la', 't_start'),
                            'T_vc': ('rv lv', 'T_c'), 'T_vr': ('rv lv', 'T_r'), 't_vstart': ('rv lv', 't_start'),
                            'R_ASD': ('asd_shunt', 'R')})
for _v in VALVES:
    for _k in ('K_vo', 'K_vc', 'M_rg', 'M_st', 'A_nn', 'v_ref', 'Rmod_valve'):
        HEART_PARAM_TARGETS[f'{_k}_{_v}'] = (_v, _k)

# flat heart control inputs (boundary conditions; 0 unless a controller drives them) -> (submodules,
# boundary condition); a model that leaves one unconnected sets its value as a parameter
CONTROL_PORTS = {'u_intraThor': ('ra rv la lv', 'u_ext'), 'Delta_E_rv': ('rv', 'Delta_E'),
                 'Delta_E_lv': ('lv', 'Delta_E'), 'Delta_T': (CLOCK, 'Delta_T')}
# flat heart ports the module array connects to vessels: no parameter
CONNECTED_PORTS = ('u_root', 'u_par', 'v_ivc', 'v_svc', 'v_pvn')

# heart_LVprop: the chamber parameter -> (the left-ventricle parameter it is computed from, factor)
LVPROP = {'E_A_rv': ('E_lv_A', 0.8), 'E_A_ra': ('E_lv_A', 0.02), 'E_A_la': ('E_lv_A', 0.02),
          'E_B_la': ('E_lv_B', 0.9), 'E_B_ra': ('E_lv_B', 0.9), 'E_B_rv': ('E_lv_B', 0.6)}
LVPROP_VERSIONS = [('heart', 'vp_LVprop')]

# flat heart variable -> (instance after the split, variable); instance heart_clock is the clock submodule
HEART_OUTPUT_MAP = {
    'u_ra': ('ra', 'u'), 'u_rv': ('rv', 'u'), 'u_la': ('la', 'u'), 'u_lv': ('lv', 'u'),
    'q_ra': ('ra', 'q'), 'q_rv': ('rv', 'q'), 'q_la': ('la', 'q'), 'q_lv': ('lv', 'q'),
    'v_trv': ('trv', 'v'), 'v_puv': ('puv', 'v'), 'v_miv': ('miv', 'v'), 'v_aov': ('aov', 'v'),
    'zeta_trv': ('trv', 'zeta'), 'zeta_puv': ('puv', 'zeta'), 'zeta_miv': ('miv', 'zeta'), 'zeta_aov': ('aov', 'zeta'),
    'zeta_trv_pre': ('trv', 'zeta_pre'), 'zeta_puv_pre': ('puv', 'zeta_pre'),
    'zeta_miv_pre': ('miv', 'zeta_pre'), 'zeta_aov_pre': ('aov', 'zeta_pre'),
    'e_a': ('ra', 'e'), 'e_v': ('lv', 'e'), 's': ('heart_clock', 's'), 'mt': ('heart_clock', 'mt'),
    'chi_a': ('ra', 'chi'), 'chi_v': ('lv', 'chi'), 'v_asd': ('asd_shunt', 'v'),
    'T_wCont': ('heart_clock', 'T_eff'),
    'chi_afloor': ('ra', 'chi_floor'), 'chi_vfloor': ('lv', 'chi_floor'),
    'chi_afloor_final': ('ra', 'chi_floor_final'), 'chi_vfloor_final': ('lv', 'chi_floor_final'),
    'R_lin_trv': ('trv', 'R_lin'), 'R_lin_puv': ('puv', 'R_lin'), 'R_lin_miv': ('miv', 'R_lin'), 'R_lin_aov': ('aov', 'R_lin'),
    'vel_trv': ('trv', 'vel'), 'vel_puv': ('puv', 'vel'), 'vel_miv': ('miv', 'vel'), 'vel_aov': ('aov', 'vel'),
    'E_lv_A_wCont': ('lv', 'E_A_eff'), 'E_rv_A_wCont': ('rv', 'E_A_eff'),
    'T_ac_wCont': ('ra', 'T_c_eff'), 'T_ar_wCont': ('ra', 'T_r_eff'),
    'T_vc_wCont': ('lv', 'T_c_eff'), 'T_vr_wCont': ('lv', 'T_r_eff'),
    't_astart_norm': ('ra', 't_start_norm'), 't_vstart_norm': ('lv', 't_start_norm'),
}
for _v in VALVES:
    for _k in ('A_eff', 'B', 'L'):
        HEART_OUTPUT_MAP[f'{_k}_{_v}'] = (_v, _k)
# flat heart variables with no single variable after the split
NO_SPLIT_OUTPUT = {'q_heart': 'sum of the four chambers (no single variable after the split)',
                   'q': 'sum of the four chambers (no single variable after the split)'}


DESCRIPTION = ('circulatory_autogen\'s flat heart -> the heart supermodule, for cuflynx-upgrade heart. '
               'heart_versions: the split version replacing each flat version, instances it adds, and the '
               'parameterisation it takes when not the default. '
               'parameters and outputs: each flat name -> its submodule (under the heart\'s instance) or '
               'instance; parameter values are multiplied by factor. derived: parameters the listed flat '
               'versions compute from another (a named parameterisation\'s derivations compute them in the '
               'model). rho, T, T_min and l_eff stay global. Written by python -m '
               'physiome_modules_testing.release renames from physiome_modules_testing/heart_renames.py.')


def _target(instance, **rest):
    instance = CLOCK if instance == 'heart_clock' else instance
    where = {'instance': instance} if instance == ASD_SHUNT['name'] else {'submodule': instance}
    return dict(where, **rest)


def _variables(version, kind):
    return [v[0] for v in version.config['variables_and_units'] if v[3] == kind]


def submodule_versions(heart_version):
    '''{submodule name: Version} of a split heart version (its module array).'''
    from physiome_modules_testing import library
    v = library.load_version('heart', heart_version)
    with open(os.path.join(v.dir, f'heart_{heart_version}_module_array.json')) as f:
        return {r['name']: library.load_version(r['module_type'], r['module_subtype']) for r in json.load(f)}


def section():
    '''modules/renames.json's "heart_parameters" section, from the maps above and the flat heart
    versions' own global constants and variables.'''
    from physiome_modules_testing import library
    flat = {pair: library.load_version(*pair) for pair in HEART_VERSIONS}
    constants = sorted({c for v in flat.values() for c in _variables(v, 'global_constant')} - set(SHARED_GLOBALS))
    variables = sorted({c for v in flat.values() for c in _variables(v, 'variable')})
    ports = sorted({c for v in flat.values() for c in _variables(v, 'boundary_condition')} & set(CONTROL_PORTS))
    targets = dict(HEART_PARAM_TARGETS, **CONTROL_PORTS)
    params = [{'old': old, 'new': [_target(i, param=targets[old][1], factor=1.0) for i in targets[old][0].split()]}
              for old in constants + ports]
    derived = [{'old': base, 'new': [_target(new.rsplit('_', 1)[1], param=new.rsplit('_', 1)[0], factor=factor)],
                'heart_versions': [list(p) for p in LVPROP_VERSIONS],
                'formula': f'{new} = {factor} * {base}'} for new, (base, factor) in sorted(LVPROP.items())]
    outputs = [{'old': old, 'new': _target(HEART_OUTPUT_MAP[old][0], variable=HEART_OUTPUT_MAP[old][1])}
               if old in HEART_OUTPUT_MAP else {'old': old, 'new': None, 'reason': NO_SPLIT_OUTPUT[old]}
               for old in variables]
    return {'version': SECTION_VERSION,
            'description': DESCRIPTION,
            'heart_versions': [{'from': list(pair), 'to': ['heart', new],
                                **({'add_instances': ADDED_INSTANCES[pair]} if pair in ADDED_INSTANCES else {}),
                                **({'parameterisation': PARAMETERISATIONS[pair]} if pair in PARAMETERISATIONS else {})}
                               for pair, new in sorted(HEART_VERSIONS.items())],
            'parameters': params, 'derived': derived, 'outputs': outputs}
