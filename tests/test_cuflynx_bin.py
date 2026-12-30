"""CUFLYNX_BIN names the CUFLynx program: without one there, the pipeline and OMEX tests skip."""
import os
import subprocess
import sys

import pytest

from physiome_modules_testing import phlynx
from physiome_modules_testing.bridges.cuflynx import simulate_omex


@pytest.fixture(params=['folder', 'missing', 'not executable'])
def no_program(request, tmp_path):
    path = tmp_path / 'CUFLynx'
    if request.param == 'folder':
        path.mkdir()
    elif request.param == 'not executable':
        path.write_bytes(b'')
        path.chmod(0o644)
    return str(path)


def test_cuflynx_bin_without_a_program_is_unavailable(no_program, monkeypatch):
    monkeypatch.setenv('CUFLYNX_BIN', no_program)
    with pytest.raises(phlynx.PipelineUnavailable, match='no CUFLynx binary'):
        phlynx.cuflynx_bin()


def test_simulate_omex_without_a_program_is_unsupported(no_program, tmp_path):
    job = tmp_path / 'job.json'
    job.write_text('{"models": []}')
    r = subprocess.run([sys.executable, simulate_omex.__file__, str(job)], capture_output=True, text=True,
                       env=dict(os.environ, CUFLYNX_BIN=no_program), timeout=60)
    assert r.returncode == 3, r.stderr
    assert 'BRIDGE_UNSUPPORTED: no CUFLynx binary' in r.stderr


def test_cuflynx_bin_returns_the_program(tmp_path, monkeypatch):
    program = tmp_path / 'CUFLynx'
    program.write_bytes(b'')
    program.chmod(0o755)
    monkeypatch.setenv('CUFLYNX_BIN', str(program))
    assert phlynx.cuflynx_bin() == str(program)
