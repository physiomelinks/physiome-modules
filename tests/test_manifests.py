"""phlynx-manifest.json (schema version 2), as python -m physiome_modules_testing.manifests writes it."""
import copy
import functools
import json
import os
from collections import Counter

import jsonschema
import pytest

from physiome_modules_testing import manifests, paths


@functools.lru_cache(maxsize=None)
def _schema():
    with open(manifests.SCHEMA_PATH) as f:
        return json.load(f)


@functools.lru_cache(maxsize=None)
def _expected():
    return manifests.expected()


def _v2():
    return copy.deepcopy(_expected()[manifests.PHLYNX_MANIFEST][0])


def _errors(manifest):
    return [e.message for e in jsonschema.Draft202012Validator(_schema()).iter_errors(manifest)]


def test_schema_is_valid():
    jsonschema.Draft202012Validator.check_schema(_schema())


def test_generated_manifest_validates():
    assert not _errors(_v2())


def test_every_version_once():
    manifest, count = _expected()[manifests.PHLYNX_MANIFEST]
    assert count == _expected()['all.json'][1]
    assert len(manifest['modules']) == count
    duplicates = [i for i, n in Counter(e['id'] for e in manifest['modules']).items() if n > 1]
    assert not duplicates, f'ids listed twice: {duplicates}'


def test_paths_exist():
    root = paths.roots().repo_root
    missing = [p for p in manifests.manifest_paths(_v2()) if not os.path.isfile(os.path.join(root, p))]
    assert not missing, f'missing: {missing}'


def test_supermodules_list_only_their_config():
    supermodules = [e for e in _v2()['modules'] if e['format'] == 'supermodule']
    assert supermodules
    assert all(list(e['files']) == ['config'] for e in supermodules)


def test_cellml_versions_list_their_cellml():
    cellml = [e for e in _v2()['modules'] if e['format'] == 'cellml']
    assert cellml
    assert all('cellml' in e['files'] for e in cellml)


def test_fields_come_from_the_config():
    entry = next(e for e in _v2()['modules'] if e['id'] == 'heart/Argus2026_v01')
    with open(os.path.join(paths.roots().repo_root, entry['files']['config'])) as f:
        config = json.load(f)[0]
    assert entry['licence'] == config['licence']
    assert entry['required_citations'] == config['required_citations']
    assert entry['default_parameterisation'] == config['default_parameterisation']
    assert entry['description'] == config['description']
    assert entry['category'] == 'heart'


@pytest.mark.parametrize('break_it', [
    lambda m: m['modules'][0].pop('id'),
    lambda m: m['modules'][0].update(format='sbml'),
    lambda m: m['modules'][0]['files'].update(cellml='/abs/path.cellml'),
    lambda m: next(e for e in m['modules'] if e['format'] == 'supermodule')['files'].update(cellml='x.cellml'),
    lambda m: m.update(schemaVersion=1),
], ids=['no id', 'unknown format', 'absolute path', 'supermodule with CellML', 'schema version 1'])
def test_schema_rejects(break_it):
    manifest = _v2()
    break_it(manifest)
    assert _errors(manifest)


def test_empty_metadata_counts():
    counts = manifests.empty_metadata({'modules': [
        {'title': '', 'description': 'd', 'keywords': []},
        {'title': 't', 'description': '', 'keywords': ['k']},
    ]})
    assert counts == {'title': 1, 'description': 1, 'keywords': 1}


def test_every_version_has_search_metadata():
    # The PhLynx catalogue searches title, description and keywords: every version needs all three.
    manifest = _v2()
    missing = {e['id']: [key for key in ('title', 'description', 'keywords') if not e[key]]
               for e in manifest['modules'] if not (e['title'] and e['description'] and e['keywords'])}
    assert manifests.empty_metadata(manifest) == {'title': 0, 'description': 0, 'keywords': 0}, missing


def test_manifest_paths_reads_both_versions():
    v1 = {'collections': {'modules': [{'path': 'a.cellml'}], 'configs': [{'path': 'a.json'}], 'units': []}}
    v2 = {'modules': [{'files': {'config': 'b.json', 'cellml': 'b.cellml'}}], 'templates': ['t.cellml']}
    assert manifests.manifest_paths(v1) == ['a.cellml', 'a.json']
    assert manifests.manifest_paths(v2) == ['b.json', 'b.cellml', 't.cellml']


def test_cellml_path_comes_from_component_file():
    import dataclasses
    from physiome_modules_testing.library import load_version
    version = load_version('efferent_respiratory_effector', 'Albanese2016_v01')
    units = os.path.basename(version.units_path)
    other = dataclasses.replace(version, config={**version.config, 'module_file': units})
    assert manifests.entry_v2(other)['files']['cellml'].endswith('/' + units)
    assert [e['file'] for e in manifests.build([other])['collections']['modules']][:1] == [units]
