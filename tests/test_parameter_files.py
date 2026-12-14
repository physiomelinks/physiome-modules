'''tools/parameter_files.py: write_model_parameters writes a model's nested parameters file and renames
``{variable}_{vessel}`` rows ``<vessel>/<variable>`` through libcuflynx's ``parameter-names``.'''
import importlib.util
import json
import os
import shutil
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, 'tools'))
_spec = importlib.util.spec_from_file_location('parameter_files', os.path.join(ROOT, 'tools', 'parameter_files.py'))
parameter_files = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(parameter_files)

MODEL = os.path.join(ROOT, 'system_models', 'diffusion', 'diffusion_2d_triangles')


def test_write_model_parameters_renames_against_the_module_array(tmp_path):
    array = tmp_path / 'm_module_array.json'
    shutil.copy(os.path.join(MODEL, 'diffusion_2d_triangles_module_array.json'), array)
    rows = [{'variable_name': 'sigma_diff', 'units': 'm2_per_s', 'value': '2.41e-09', 'data_reference': 'test'},
            {'variable_name': 'V_P_t0', 'units': 'm3', 'value': '4e-15', 'data_reference': 'test'}]
    path = parameter_files.write_model_parameters(str(tmp_path / 'p' / 'p_parameters.json'), rows, array,
                                                  [os.path.join(ROOT, 'modules')])
    with open(path) as f:
        written = json.load(f)
    assert written['global']['sigma_diff']['value'] == 2.41e-09
    assert written['t0']['V_P']['value'] == 4e-15
