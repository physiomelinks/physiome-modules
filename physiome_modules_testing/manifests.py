"""
Rewrite the PhLynx manifests (manifests/*.json) of the repo under test (physiome_modules_testing.paths) for the
versions layout (modules/<category>/<module_type>/versions/<version>/..., nested module_types inside
their parent's directory, e.g. modules/heart/chamber/versions/vv/).

all.json lists every version of the repo's modules/ (not the extra libraries': a manifest's paths
are relative to the repo). Curated manifests list the versions under some paths of modules/
(categories or module_types, each with what is nested in it), from pyproject.toml:

    [tool.physiome_modules_testing.manifests]
    "index.json" = ["vessels", "heart"]

Each version contributes the CellML file its config's component_file names, its config and units file, named "<module_type> (<version>)";
a supermodule version has only its config. The PhLynx templates file
(manifests/template_modules.cellml), where there is one, is listed under "templates".

phlynx-manifest.json (schema version 2, physiome_modules_testing/data/phlynx_manifest.schema.json) lists
every version once, with what a catalogue needs to find it: its id, category, licence, citations,
default parameterisation, title, description and keywords, and the paths of its files.

    python -m physiome_modules_testing.manifests          # make manifests
"""
import json
import os
from datetime import datetime, timezone

from physiome_modules_testing import paths
from physiome_modules_testing.library import all_versions

TEMPLATE_NAME = 'template_modules.cellml'
PHLYNX_MANIFEST = 'phlynx-manifest.json'
SCHEMA_VERSION = 2
SCHEMA_PATH = os.path.join(os.path.dirname(__file__), 'data', 'phlynx_manifest.schema.json')


def manifest_selection(roots=None):
    '''{manifest file name: path prefixes under modules/, or None for every version}: all.json, plus
    [tool.physiome_modules_testing.manifests].'''
    roots = roots or paths.roots()
    selection = {}
    for name, prefixes in (roots.settings.get('manifests') or {}).items():
        selection[name] = [prefixes] if isinstance(prefixes, str) else list(prefixes)
    selection['all.json'] = None
    return selection


def _rel(path):
    return os.path.relpath(path, paths.roots().repo_root).replace(os.sep, '/')


def _selected(versions, prefixes):
    if prefixes is None:
        return versions
    out = []
    for v in versions:
        where = v.mtype.relpath
        if any(where == p or where.startswith(p + '/') for p in prefixes):
            out.append(v)
    return out


def build(versions):
    collections = {'modules': [], 'configs': [], 'units': []}
    for v in versions:
        name = f'{v.vessel_type} ({v.name})'
        for key, path in (('modules', v.component_path), ('configs', v.config_path), ('units', v.units_path)):
            if path and os.path.isfile(path) and not (key != 'configs' and v.is_supermodule):
                collections[key].append({'name': name, 'file': os.path.basename(path), 'path': _rel(path)})
    template = os.path.join(paths.roots().manifests_dir, TEMPLATE_NAME)
    if os.path.isfile(template):
        collections['modules'].append({'name': 'templates', 'file': TEMPLATE_NAME, 'path': _rel(template)})
    return {'generatedAt': _generated_at(), 'collections': collections}


def _generated_at():
    return datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')


def entry_v2(v):
    '''phlynx-manifest.json's entry for a version. Title and keywords are empty until configs give them; the
    description is the config's "description", else empty.'''
    config = v.raw_entry or v.config
    files = {'config': _rel(v.config_path)}
    for key, path in (('cellml', v.component_path), ('units', v.units_path), ('annotations', v.path('annotations.ttl'))):
        if path and os.path.isfile(path):
            files[key] = _rel(path)
    return {
        'id': v.key,
        'category': v.mtype.group,
        'module_type': v.vessel_type,
        'version': v.name,
        'format': v.format,
        'title': config.get('title') or '',
        'description': config.get('description') or '',
        'keywords': list(config.get('keywords') or []),
        'licence': v.licence or '',
        'required_citations': v.required_citations,
        'default_parameterisation': config.get('default_parameterisation') or '',
        'files': files,
    }


def build_v2(versions):
    '''phlynx-manifest.json: every version, with its search metadata and file paths.'''
    manifest = {'schemaVersion': SCHEMA_VERSION, 'generatedAt': _generated_at(),
                'modules': [entry_v2(v) for v in versions]}
    template = os.path.join(paths.roots().manifests_dir, TEMPLATE_NAME)
    if os.path.isfile(template):
        manifest['templates'] = [_rel(template)]
    return manifest


def manifest_paths(manifest):
    '''The repo paths a manifest lists, v1 or v2.'''
    if 'collections' in manifest:
        return [e['path'] for entries in manifest['collections'].values() for e in entries]
    return [p for e in manifest['modules'] for p in e['files'].values()] + manifest.get('templates', [])


def empty_metadata(manifest):
    '''{field: number of phlynx-manifest.json entries with it empty}, for title, description and keywords.'''
    return {key: sum(1 for e in manifest['modules'] if not e[key]) for key in ('title', 'description', 'keywords')}


def expected():
    '''{manifest file name: (its manifest, number of versions)} as main() writes them.'''
    versions = sorted(all_versions(), key=lambda v: (v.mtype.relpath.lower(), v.name.lower()))
    out = {filename: (build(chosen), len(chosen))
           for filename, prefixes in manifest_selection().items()
           for chosen in [_selected(versions, prefixes)]}
    out[PHLYNX_MANIFEST] = (build_v2(versions), len(versions))
    return out


def main(argv=None):
    import argparse
    argparse.ArgumentParser(description='Rewrite manifests/*.json for the repo under test').parse_args(argv)
    manifests_dir = paths.roots().manifests_dir
    os.makedirs(manifests_dir, exist_ok=True)
    for filename, (manifest, count) in expected().items():
        with open(os.path.join(manifests_dir, filename), 'w') as f:
            json.dump(manifest, f, indent=2)
            f.write('\n')
        print(f'wrote {_rel(os.path.join(manifests_dir, filename))} ({count} versions)')
        if filename == PHLYNX_MANIFEST:
            print('  empty: ' + ', '.join(f'{key} {n}' for key, n in empty_metadata(manifest).items()))


if __name__ == '__main__':
    main()
