# The suite lives in the package (physiome_modules_testing/suite/test_structure.py), so other repos can run it too.
from physiome_modules_testing.suite.test_structure import *  # noqa: F401,F403
from physiome_modules_testing.suite import test_structure as structure


def _model(tmp_path, files):
    mdir = tmp_path / 'cell'
    for f in ('cell_module_array.json', 'cell_system.yaml', *files):
        (mdir / f).parent.mkdir(parents=True, exist_ok=True)
        (mdir / f).write_text('{}')
    return mdir


def _problems(mdir):
    problems = []
    structure._check_system_model(str(mdir), problems)
    return [p.split(': ', 1)[1].split(' (')[0] for p in problems]


def test_system_model_holds_its_parameter_sets_in_parameterisations(tmp_path):
    """A system model's values are its default set, parameterisations/default/default_parameters.json; a
    parameters file beside the module array, or no default set, is refused."""
    mdir = _model(tmp_path, ['parameterisations/default/default_parameters.json', 'reference/cell.cellml'])
    assert _problems(mdir) == []
    (mdir / 'cell_parameters.json').write_text('{}')
    (mdir / 'parameterisations' / 'default' / 'default_parameters.json').unlink()
    (mdir / 'parameterisations' / 'other').mkdir()
    assert _problems(mdir) == ['unexpected file cell_parameters.json', 'missing default_parameters.json',
                               'unexpected directory other']


def test_system_model_holds_its_calibration_workflow_beside_its_default_set(tmp_path):
    """A model with a calibration workflow holds it in parameterisations/default/, beside its result and the
    calibration's record, with its functions file, obs_data, protocols/ and SOURCES.md; uncalibrated/ holds only
    the values it starts from (and notes). Workflow files beside the module array or in uncalibrated/, a workflow
    without an uncalibrated set, or an uncalibrated set without a workflow, are refused."""
    mdir = _model(tmp_path, ['parameterisations/default/default_parameters.json',
                             'parameterisations/default/default_calibration.json',
                             'parameterisations/default/cell_calibration_workflow.json',
                             'parameterisations/default/cell_operation_funcs.py',
                             'parameterisations/default/cell_obs_data.json',
                             'parameterisations/default/protocols/fig1_obs_data.json',
                             'parameterisations/default/SOURCES.md',
                             'parameterisations/uncalibrated/uncalibrated_parameters.json',
                             'parameterisations/uncalibrated/notes.md'])
    assert _problems(mdir) == []
    unc = mdir / 'parameterisations' / 'uncalibrated'
    (mdir / 'cell_calibration_workflow.json').write_text('{}')
    (mdir / 'protocols').mkdir()
    (unc / 'cell_operation_funcs.py').write_text('')
    (unc / 'cell_obs_data.json').write_text('{}')
    (unc / 'protocols').mkdir()
    (mdir / 'parameterisations' / 'default' / 'helpers.py').write_text('')
    (mdir / 'parameterisations' / 'default' / 'workflows').mkdir()
    assert _problems(mdir) == ['unexpected file cell_calibration_workflow.json', 'unexpected file helpers.py',
                               'unexpected directory workflows', 'unexpected file cell_obs_data.json',
                               'unexpected file cell_operation_funcs.py', 'unexpected directory protocols',
                               'unexpected directory protocols']


def test_a_calibration_workflow_and_an_uncalibrated_set_come_together(tmp_path):
    with_workflow = _model(tmp_path / 'a', ['parameterisations/default/default_parameters.json',
                                            'parameterisations/default/cell_calibration_workflow.json'])
    assert _problems(with_workflow) == ['missing directory uncalibrated/']
    without = _model(tmp_path / 'b', ['parameterisations/default/default_parameters.json',
                                      'parameterisations/uncalibrated/uncalibrated_parameters.json'])
    assert _problems(without) == ['uncalibrated/ without default/cell_calibration_workflow.json']


def test_version_may_hold_a_phlynx_annotations_sidecar(tmp_path):
    """A version may hold PhLynx's annotation sidecar, {module_type}_{version}_annotations.ttl; another .ttl is
    refused."""
    for f in ('chamber_v1_annotations.ttl', 'chamber_v1_bondgraph.ttl', 'chamber_v1_notes.ttl'):
        (tmp_path / f).write_text('')
    problems = []
    structure._check_files('version', str(tmp_path), {'module_type': 'chamber', 'version': 'v1'}, problems)
    assert [p.split(': ', 1)[1].split(' (')[0] for p in problems if 'unexpected' in p] == [
        'unexpected file chamber_v1_notes.ttl']


def test_module_type_may_hold_shared_parameters(tmp_path):
    """A module_type may hold parameters.json, the values and sources its versions share; another file is
    refused."""
    for f in ('parameters.json', 'cell_parameters.json'):
        (tmp_path / f).write_text('{}')
    problems = []
    structure._check_files('module_type', str(tmp_path), {'module_type': 'cell'}, problems)
    assert [p.split(': ', 1)[1].split(' (')[0] for p in problems] == ['unexpected file cell_parameters.json']


def test_parameterisation_may_hold_derivations(tmp_path):
    """A parameterisation may hold libcuflynx derivations beside its parameters: {parameterisation}_derivations.json
    and the CellML files it names; other code is refused."""
    for f in ('p_parameters.json', 'p_derivations.json', 'ratio.cellml', 'ratio.py'):
        (tmp_path / f).write_text('')
    problems = []
    structure._check_files('parameterisation', str(tmp_path), {'parameterisation': 'p'}, problems)
    assert [p.split(': ', 1)[1].split(' (')[0] for p in problems] == ['unexpected file ratio.py']



def test_a_config_row_twice_or_missing_from_the_cellml_is_an_error():
    """libcuflynx declares a variable listed twice twice, which libcellml refuses; a config variable the CellML
    component lacks has no equation. Both are errors, so a version with one fails unless it is a known issue."""
    import copy
    import dataclasses
    from physiome_modules_testing.library import load_version
    version = load_version('efferent_respiratory_effector', 'Albanese2016_v01')
    assert not structure.version_problems(version)[0]
    config = copy.deepcopy(version.config)
    config['variables_and_units'] += [config['variables_and_units'][0], ['not_in_cellml', 'second', 'access', 'variable']]
    errors, _ = structure.version_problems(dataclasses.replace(version, config=config))
    name = config['variables_and_units'][0][0]
    assert errors == [f'{version.key}: variable {name} listed more than once in variables_and_units',
                      f'{version.key}: config variable not_in_cellml is not in CellML component {config["module_type"]}']


def test_a_component_file_off_the_naming_rule_or_missing_is_an_error():
    """The config's component_file must be <module_type>_<version>_modules.cellml and exist: the manifests list
    the file it names."""
    import dataclasses
    from physiome_modules_testing.library import load_version
    version = load_version('efferent_respiratory_effector', 'Albanese2016_v01')
    assert version.component_file_problem() is None
    renamed = dataclasses.replace(version, config={**version.config, 'module_file': 'other_modules.cellml'})
    assert structure.version_problems(renamed)[0] == [
        f'{version.key}: component_file is other_modules.cellml, not {os.path.basename(version.cellml_path)}']
    missing = dataclasses.replace(version, name='no_such_version')
    missing = dataclasses.replace(missing, config={**version.config, 'module_file': os.path.basename(missing.cellml_path)})
    assert structure.version_problems(missing)[0] == [
        f'{missing.key}: component_file {os.path.basename(missing.cellml_path)} does not exist']
