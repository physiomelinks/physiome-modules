# The CUFLynx bridge (physiome_modules_testing/bridges/cuflynx/simulate_omex.py), apart from a CUFLynx binary.
import importlib.util
import json
import os
import threading
import zipfile
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

HERE = os.path.dirname(os.path.abspath(__file__))
_spec = importlib.util.spec_from_file_location(
    'simulate_omex', os.path.join(HERE, '..', 'physiome_modules_testing', 'bridges', 'cuflynx', 'simulate_omex.py'))
bridge = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(bridge)

# a constants-only network as PhLynx exports it: the values in instance_parameters, mapped into the module
CELLML = """<?xml version="1.0"?>
<model xmlns="http://www.cellml.org/cellml/2.0#" name="m">
  <component name="environment">
    <variable name="t" units="second" interface="public"/>
    <variable name="clock" units="second" initial_value="0"/>
  </component>
  <component name="instance_parameters">
    <variable name="v_1" units="m3_per_s" initial_value="4.28e-06" interface="public"/>
  </component>
  <component name="mod">
    <variable name="t" units="second" interface="public"/>
    <variable name="v_1" units="m3_per_s" interface="public_and_private"/>
    <variable name="q" units="m3" interface="public_and_private"/>
  </component>
  <connection component_1="environment" component_2="mod"><map_variables variable_1="t" variable_2="t"/></connection>
  <connection component_1="instance_parameters" component_2="mod"><map_variables variable_1="v_1" variable_2="v_1"/></connection>
</model>
"""


def test_constant_values_follow_connections():
    c = bridge.constant_values(CELLML)
    assert c['mod/v_1'] == 4.28e-06 and c['instance_parameters/v_1'] == 4.28e-06
    assert 'mod/q' not in c and 'mod/t' not in c


def test_a_requested_constant_is_reported_over_the_run(tmp_path):
    omex = tmp_path / 'x.omex'
    with zipfile.ZipFile(omex, 'w') as z:
        z.writestr('manifest.xml', '<omexManifest xmlns="http://identifiers.org/combine.specifications/omex-manifest">'
                   '<content location="./model.cellml" format="http://identifiers.org/combine.specifications/cellml" '
                   'master="true"/></omexManifest>')
        z.writestr('model.cellml', CELLML)
    res = {'time': [0.0, 0.5, 1.0], 'outputs': {'environment/clock': [0.0, 0.5, 1.0]}}
    bridge.add_constant_outputs(res, ['mod/v_1', 'mod/q'], str(omex))
    assert res['outputs']['mod/v_1'] == [4.28e-06] * 3
    assert 'mod/q' not in res['outputs'] and res['constant_outputs'] == ['mod/v_1']


ARCHIVE_SETTINGS = {'solver': 'CVODE_myokit', 'solver_info': {
    'method': 'CVODE', 'rtol': 1e-7, 'atol': 1e-7, 'MaximumNumberOfSteps': 500, 'MaximumStep': 0}, 'dt': 0.001}


class FakeCUFLynx(BaseHTTPRequestHandler):
    """CUFLynx 0.8.0's handling of solver settings: an uploaded archive's replace the app's
    (#368), and POST /api/config replaces them all and answers with them."""
    engine = {}
    simulated = []
    config_status = 200

    def log_message(self, *args):
        pass

    def _answer(self, status, body):
        data = json.dumps(body).encode()
        self.send_response(status)
        self.send_header('Content-Type', 'application/json')
        self.end_headers()
        self.wfile.write(data)

    def do_POST(self):
        body = self.rfile.read(int(self.headers['Content-Length']))
        if self.path == '/api/omex/upload':
            self.engine.update(solver=ARCHIVE_SETTINGS['solver'],
                               solver_info=dict(ARCHIVE_SETTINGS['solver_info']), dt=ARCHIVE_SETTINGS['dt'])
            return self._answer(200, {'model_id': 'm1', 'odes': ['mod/q']})
        if self.path == '/api/config':
            if self.config_status != 200:
                return self._answer(self.config_status, {'detail': 'refused'})
            si = dict(json.loads(body)['solver_info'])
            self.engine.update(solver=json.loads(body)['solver'], dt=si.pop('dt', self.engine.get('dt')), solver_info=si)
            return self._answer(200, {'solver': self.engine['solver'],
                                      'solver_info': dict(self.engine['solver_info'], dt=self.engine['dt'])})
        if self.path == '/api/simulate':
            self.simulated.append(json.loads(json.dumps(self.engine)))
            return self._answer(200, {'time': [0.0, 0.5, 1.0], 'outputs': {'mod/q': [0.0, 1.0, 2.0]}})
        self._answer(404, {})


def _run_on_fake(tmp_path, monkeypatch, config_status=200):
    FakeCUFLynx.engine, FakeCUFLynx.simulated, FakeCUFLynx.config_status = {}, [], config_status
    server = ThreadingHTTPServer(('127.0.0.1', 0), FakeCUFLynx)
    threading.Thread(target=server.serve_forever, daemon=True).start()

    class Proc:
        def terminate(self):
            server.shutdown()

        def wait(self, timeout=None):
            pass
    monkeypatch.setattr(bridge, 'launch', lambda binary: (
        Proc(), f'http://127.0.0.1:{server.server_address[1]}', {'version': 'fake'}))
    omex = tmp_path / 'x.omex'
    with zipfile.ZipFile(omex, 'w') as z:
        z.writestr('model.cellml', CELLML)
    out = tmp_path / 'out.json'
    job = {'models': [{'id': 'x', 'omex': str(omex), 'sim_time': 1.0, 'dt': 0.01, 'out': str(out)}],
           'solver_info': {'rtol': 1e-10, 'atol': 1e-12}}
    summary = bridge.run(job, 'fake-binary')
    return summary, json.loads(out.read_text())


def test_an_archive_carrying_looser_tolerances_is_run_at_the_bridges(tmp_path, monkeypatch):
    summary, res = _run_on_fake(tmp_path, monkeypatch)
    assert summary[0]['ok'], res
    assert FakeCUFLynx.simulated == [{'solver': 'CVODE_myokit', 'dt': 0.01, 'solver_info': {
        'method': 'CVODE', 'rtol': 1e-10, 'atol': 1e-12}}]     # nothing of the archive's is left


def test_a_refused_config_fails_the_model_with_the_apps_answer(tmp_path, monkeypatch):
    summary, res = _run_on_fake(tmp_path, monkeypatch, config_status=422)
    assert not summary[0]['ok'] and res['stage'] == 'config'
    assert res['error'].startswith('config 422') and 'refused' in res['error']
    assert FakeCUFLynx.simulated == []
