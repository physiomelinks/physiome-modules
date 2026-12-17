'''The release: modules/renames.json in step with legacy_renames(), the module pairs libcuflynx writes
itself, and a reproducible slim release asset (physiome_modules_testing.release).'''
import hashlib
import json
import os
import re
import subprocess
import tarfile

import pytest

from physiome_modules_testing import heart_renames, library, release

ROOT = release.repo_root()

# (module_type, module_subtype) pairs libcuflynx names in its code (1D coupling: ModelParsers,
# convert_0d_to_1d, CVSCellMLGenerator), so every release must have them
LIBCUFLYNX_PAIRS = [('FV1D_vessel', 'vp'), ('FV1D_vessel', 'pv'), ('FV1D_vessel', 'vv'), ('FV1D_vessel', 'nn'),
                    ('FV1D_solver', 'nn'), ('FV1D_volume_sum', 'nn')]
# module_types libcuflynx's C++ generator treats specially (generators/cpp/api.py PROCESS_COORDINATORS)
LIBCUFLYNX_TYPES = ['coupler']


def committed(path):
    return subprocess.run(['git', '-C', ROOT, 'ls-files', '--error-unmatch', path], capture_output=True).returncode == 0


def test_renames_json_is_in_step():
    path = os.path.join(ROOT, 'modules', release.RENAMES_FILE)
    with open(path) as f:
        text = f.read()
    assert text == release.renames_text(), \
        'modules/renames.json is out of step with legacy_renames(): run python -m physiome_modules_testing.release renames'


def test_renames_name_versions_the_library_has():
    index = library.version_index()
    doc = release.renames_document()
    assert doc['renames'], 'no renames'
    missing = [r['to'] for r in doc['renames'] if r['to'] is not None and tuple(r['to']) not in index]
    assert not missing, f'renames to versions the library does not have: {missing}'
    still = [r['from'] for r in doc['renames'] if tuple(r['from']) in index]
    assert not still, f'renamed pairs the library still has (a name would mean two versions): {still}'


def test_junction_entries_say_how_to_convert():
    '''Every junction entry is for cuflynx-upgrade junctions; one with no replacement joins its
    neighbours or says why there is none.'''
    rows = [r for r in release.renames_document()['renames'] if r.get('by')]
    assert rows
    for row in rows:
        assert row['by'] == release.JUNCTION_UPGRADE
        if row['to'] is None:
            assert row.get('join') or row.get('note'), row
    junctions = release.junction_renames()
    # a built-in that was renamed to a junction version is converted like that junction
    renames = {tuple(r['from']): r for r in release.renames_document()['renames']}
    assert renames[('Min_junction_2', 'vp_noI')]['to'] == junctions[('Min_junction', 'vp_noI_SI')]['to']
    assert renames[('inlet_flow', 'nn_constant_2')]['split'] == junctions[('inlet_flow', 'constant_2')]['split']


def test_a_viscoelastic_junction_converts_to_a_viscoelastic_version():
    '''A junction with a viscoelastic wall (K_tube_visco) keeps it: its replacement is a _visco version.'''
    rows = [r for r in release.junction_renames().values() if r['from'][1].endswith('_visco') and r['to']]
    assert rows
    lost = [(r['from'], r['to']) for r in rows if not r['to'][1].endswith('_visco')]
    assert not lost, f'junctions converted to a version without the viscoelastic wall: {lost}'


def test_builtin_same_maths_versions_keep_the_builtin_component():
    '''The versions BUILTIN_SAME_MATHS maps circulatory_autogen's built-ins to are where renames.json
    sends them, and each is a version of its own (its component named <built-in>_OLD).'''
    renames = {tuple(r['from']): tuple(r['to']) for r in release.renames_document()['renames'] if r['to']}
    index = library.version_index()
    for old, new in library.BUILTIN_SAME_MATHS.items():
        assert renames[old] == new
        with open(index[new].path('modules_config.json')) as f:
            entry = json.load(f)[0]
        assert entry['component_type'] == f'{old[0]}_OLD'


def _heart_targets(split, flat_pair):
    '''{(where, name): (constants, CellML variable names, boundary conditions)} of the instances a split
    heart version's parameters and outputs go to: ("submodule", <name>) under the heart, ("instance",
    <added instance>).'''
    targets = {('submodule', name): v for name, v in heart_renames.submodule_versions(split).items()}
    for inst in heart_renames.ADDED_INSTANCES.get(flat_pair, []):
        targets[('instance', inst['name'])] = library.load_version(inst['module_type'], inst['module_subtype'])
    out = {}
    for key, v in targets.items():
        kinds = {c[0]: c[3] for c in v.config['variables_and_units']}
        constants = {n for n, k in kinds.items() if k in ('constant', 'global_constant')}
        with open(v.cellml_path) as f:
            variables = set(re.findall(r'<variable[^>]*\bname="([^"]+)"', f.read()))
        out[key] = (constants, variables, {n for n, k in kinds.items() if k == 'boundary_condition'})
    return out


def _where(target):
    return ('instance', target['instance']) if 'instance' in target else ('submodule', target['submodule'])


@pytest.mark.parametrize('flat_pair', sorted(heart_renames.HEART_VERSIONS), ids=lambda p: '/'.join(p))
def test_heart_section_targets_exist(flat_pair):
    '''Every global constant and variable of a flat heart version maps, in renames.json's heart_parameters
    section, to a constant or CellML variable of the split version's submodule or added instance (or to
    null, for an output with no single variable); every control input to a boundary condition there.'''
    section = heart_renames.section()
    targets = _heart_targets(heart_renames.HEART_VERSIONS[flat_pair], flat_pair)
    flat = library.load_version(*flat_pair)
    kinds = {c[0]: c[3] for c in flat.config['variables_and_units']}
    params = {r['old']: r['new'] for r in section['parameters']}
    outputs = {r['old']: r['new'] for r in section['outputs']}
    derived = [r for r in section['derived'] if list(flat_pair) in r['heart_versions']]
    problems = []
    for name, kind in kinds.items():
        if kind == 'global_constant' and name not in heart_renames.SHARED_GLOBALS:
            for t in params.get(name) or [None]:
                if t is None or t['param'] not in targets[_where(t)][0]:
                    problems.append(f'constant {name} -> {t}')
        elif kind == 'boundary_condition' and name not in heart_renames.CONNECTED_PORTS:
            for t in params.get(name) or [None]:
                if t is None or t['param'] not in targets[_where(t)][2]:
                    problems.append(f'control input {name} -> {t}')
        elif kind == 'variable':
            t = outputs.get(name, 'missing')
            if t == 'missing' or (t is not None and t['variable'] not in targets[_where(t)][1]):
                problems.append(f'variable {name} -> {t}')
    for r in derived:
        problems += [f'derived {r["old"]} -> {t}' for t in r['new'] if t['param'] not in targets[_where(t)][0]]
    assert not problems, '\n'.join(problems)


def test_heart_section_rows():
    section = heart_renames.section()
    params = {r['old']: r['new'] for r in section['parameters']}
    outputs = {r['old']: r['new'] for r in section['outputs']}
    assert params['T_ac'] == [{'submodule': 'ra', 'param': 'T_c', 'factor': 1.0},
                              {'submodule': 'la', 'param': 'T_c', 'factor': 1.0}]
    assert params['R_ASD'] == [{'instance': 'asd_shunt', 'param': 'R', 'factor': 1.0}]
    rv = [r for r in section['derived'] if r['new'] == [{'submodule': 'rv', 'param': 'E_A', 'factor': 0.8}]]
    assert [(r['old'], r['heart_versions']) for r in rv] == [('E_lv_A', [['heart', 'vp_LVprop']])]
    lvprop = {c[0] for c in library.load_version('heart', 'vp_LVprop').config['variables_and_units']}
    assert not {'E_ra_A', 'E_rv_A', 'E_la_A'} & lvprop
    assert outputs['mt'] == {'submodule': 'clock', 'variable': 'mt'}
    assert outputs['q_heart'] is None
    assert params['u_intraThor'] == [{'submodule': c, 'param': 'u_ext', 'factor': 1.0} for c in ('ra', 'rv', 'la', 'lv')]
    assert params['Delta_T'] == [{'submodule': 'clock', 'param': 'Delta_T', 'factor': 1.0}]
    asd = {tuple(r['from']): r for r in section['heart_versions']}[('heart', 'vp_wCont_ASD')]
    assert asd['to'] == ['heart', 'controlled_Argus2026_v01']
    assert [i['name'] for i in asd['add_instances']] == ['asd_shunt']

    lvprop_entry = {tuple(r['from']): r for r in section['heart_versions']}[('heart', 'vp_LVprop')]
    assert lvprop_entry['parameterisation'] == 'LVprop'


@pytest.mark.parametrize('flat_pair', sorted(heart_renames.PARAMETERISATIONS), ids=lambda p: '/'.join(p))
def test_heart_section_parameterisation_derives_the_derived_rows(flat_pair):
    '''A flat version's named parameterisation exists in its split version, and its derivations set
    exactly the parameters the section's "derived" rows set for that version, from the same parameter.'''
    section = heart_renames.section()
    name = heart_renames.PARAMETERISATIONS[flat_pair]
    split = library.load_version('heart', heart_renames.HEART_VERSIONS[flat_pair])
    folder = os.path.join(split.dir, 'parameterisations', name)
    assert os.path.isfile(os.path.join(folder, f'{name}_parameters.json'))
    with open(os.path.join(folder, f'{name}_derivations.json')) as f:
        derivations = json.load(f)['derivations']
    lv = {'E_lv_A': 'lv/E_A', 'E_lv_B': 'lv/E_B'}
    rows = {(lv[r['old']], f"{t['submodule']}/{t['param']}") for r in section['derived']
            if list(flat_pair) in r['heart_versions'] for t in r['new']}
    made = {(next(iter(d['inputs'].values()))['parameter'], out) for d in derivations
            for out in d['outputs'].values()}
    assert made == rows

@pytest.mark.parametrize('pair', LIBCUFLYNX_PAIRS, ids=lambda p: '/'.join(p))
def test_libcuflynx_pairs_exist(pair):
    assert pair in library.version_index(), f'libcuflynx writes {pair} itself; the library must keep it'


@pytest.mark.parametrize('module_type', LIBCUFLYNX_TYPES)
def test_libcuflynx_module_types_exist(module_type):
    assert any(t == module_type for t, _ in library.version_index()), \
        f'libcuflynx treats module_type {module_type} specially; the library must keep it'


@pytest.mark.parametrize('tag,ok', [('v2026.11.0', True), ('v2026.01.12', True), ('v2026.13.0', False),
                                    ('2026.11.0', False), ('v2026.11', False), ('v1.2.3', False)])
def test_tags_are_calendar_tags(tag, ok):
    if ok:
        assert release.check_tag(tag) == tag
    else:
        with pytest.raises(ValueError):
            release.check_tag(tag)


@pytest.mark.parametrize('path,ok', [
    ('modules/heart/versions/vp/heart_vp_modules.cellml', True),
    ('modules/heart/versions/vp/parameterisations/default/default_parameters.json', True),
    ('modules/heart/versions/vp/heart_vp_references.bib', True),
    ('modules/renames.json', True),
    ('manifests/all.json', True),
    ('LICENSE', True),
    ('modules/heart/versions/vp/heart_vp_tests.yaml', False),
    ('modules/heart/versions/vp/heart_vp_verification_config.json', False),
    ('modules/heart/versions/vp/heart_vp_references_proposed.bib', False),
    ('modules/heart/versions/vp/risk/heart_vp_risk.json', False),
    ('modules/heart/versions/vp/figures/f.png', False),
    ('modules/README.md', False),
    ('physiome_modules_testing/release.py', False),
    ('system_models/cellular/SN_simple/SN_simple_module_array.json', True),
    ('system_models/cellular/SN_simple/SN_simple_obs_data.json', True),
    ('system_models/closed_loop_cvs/3compartment/parameterisations/default/default_parameters.json', True),
    ('system_models/cellular/SN_simple/SN_simple_system.yaml', False),
    ('system_models/cellular/SN_simple/reference/SN_simple.cellml', False),
    ('system_models/cellular/SN_simple/reference/SN_simple_module_array.json', False),
])
def test_asset_content(path, ok):
    assert release.in_asset(path) is ok


@pytest.mark.skipif(not committed('modules/renames.json'), reason='modules/renames.json is not committed yet')
def test_asset_is_reproducible_and_complete(tmp_path):
    path, digest, rel = release.build_asset('v2026.11.0', str(tmp_path / 'a'), root=ROOT)
    path2, digest2, _ = release.build_asset('v2026.11.0', str(tmp_path / 'b'), root=ROOT)
    assert digest == digest2, 'building the same commit twice gave different bytes'
    with open(path, 'rb') as f:
        assert hashlib.sha256(f.read()).hexdigest() == digest
    with open(path + '.sha256') as f:
        assert f.read() == f'{digest}  physiome-modules-v2026.11.0.tar.gz\n'
    top = 'physiome-modules-v2026.11.0/'
    with tarfile.open(path) as tar:
        members = tar.getmembers()
        names = [m.name for m in members]
        assert all(n.startswith(top) and m.isfile() for n, m in zip(names, members))
        files = {n[len(top):]: tar.extractfile(m).read() for n, m in zip(names, members)}
    meta = json.loads(files.pop(release.RELEASE_FILE))
    assert meta['tag'] == 'v2026.11.0' and meta['libcuflynx'] == rel['libcuflynx']
    assert meta['files'] == len(files) == len(meta['sha256'])
    assert all(hashlib.sha256(files[p]).hexdigest() == h for p, h in meta['sha256'].items())
    assert 'modules/renames.json' in files and 'LICENSE' in files
    assert 'system_models/closed_loop_cvs/3compartment/3compartment_module_array.json' in files
    assert all(release.in_asset(p) for p in files)
    # every version's config, CellML and units are in it
    for v in library.version_index().values():
        rel_dir = os.path.relpath(v.dir, ROOT)
        for kind in ('modules_config.json', 'modules.cellml', 'units.cellml'):
            p = os.path.relpath(v.path(kind), ROOT)
            if committed(p):
                assert p in files, f'{p} missing from the asset ({rel_dir})'


def test_libcuflynx_requirement_admits_the_first_downloading_libcuflynx():
    '''libcuflynx 0.8.1 is the first that downloads the library (Q-0309): the requirement must not warn it.'''
    from packaging.specifiers import SpecifierSet
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    assert SpecifierSet(release.libcuflynx_requirement(root)).contains('0.8.1')


def test_libcuflynx_requirement_is_the_built_commits(tmp_path):
    '''The asset's libcuflynx requirement is read from the commit being built, not the working tree.'''
    repo = tmp_path / 'r'
    (repo / 'modules').mkdir(parents=True)
    git = lambda *a: subprocess.run(['git', '-C', str(repo), *a], check=True, capture_output=True, text=True).stdout.strip()
    git('init', '-q')
    git('config', 'user.email', 't@t'); git('config', 'user.name', 't')
    (repo / 'modules' / release.RENAMES_FILE).write_text('{}\n')
    (repo / 'LICENSE').write_text('x\n')
    (repo / 'pyproject.toml').write_text('[tool.physiome_modules_testing.release]\nlibcuflynx = ">=1.0.0"\n')
    git('add', '-A'); git('commit', '-qm', 'one')
    first = git('rev-parse', 'HEAD')
    (repo / 'pyproject.toml').write_text('[tool.physiome_modules_testing.release]\nlibcuflynx = ">=2.0.0"\n')
    git('commit', '-qam', 'two')
    (repo / 'pyproject.toml').write_text('[tool.physiome_modules_testing.release]\nlibcuflynx = ">=9.0.0"\n')   # uncommitted
    assert release.libcuflynx_requirement(str(repo), first) == '>=1.0.0'
    assert release.libcuflynx_requirement(str(repo)) == '>=2.0.0'
    _, _, rel = release.build_asset('v2026.11.0', str(tmp_path / 'out'), root=str(repo), commit=first)
    assert rel['libcuflynx'] == '>=1.0.0' and rel['commit'] == first

