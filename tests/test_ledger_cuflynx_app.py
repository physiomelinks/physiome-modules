"""The ledger's fingerprint of the CUFLynx app (CUFLYNX_BIN) covers the whole unpacked release."""
import pytest

from physiome_modules_testing import ledger


@pytest.fixture
def app(tmp_path, monkeypatch):
    program = tmp_path / 'CUFLynx' / 'CUFLynx'
    (program.parent / '_internal' / 'lib').mkdir(parents=True)
    program.write_bytes(b'program')
    (program.parent / '_internal' / 'lib' / 'core.so').write_bytes(b'v1')
    monkeypatch.setenv('CUFLYNX_BIN', str(program))
    ledger.shared_inputs.cache_clear()
    yield program
    ledger.shared_inputs.cache_clear()


def _fingerprints():
    ledger.shared_inputs.cache_clear()
    return ledger.shared_inputs('pipeline'), ledger.shared_inputs('omex')


def test_changed_internal_file_changes_pipeline_and_omex(app):
    before = _fingerprints()
    (app.parent / '_internal' / 'lib' / 'core.so').write_bytes(b'v2')
    after = _fingerprints()
    assert after[0] != before[0] and after[1] != before[1]


def test_new_internal_file_changes_fingerprint(app):
    before = _fingerprints()
    (app.parent / '_internal' / 'extra.py').write_bytes(b'')
    assert _fingerprints() != before


def test_single_file_program_without_internal(tmp_path, monkeypatch):
    program = tmp_path / 'CUFLynx'
    program.write_bytes(b'one')
    monkeypatch.setenv('CUFLYNX_BIN', str(program))
    before = _fingerprints()
    program.write_bytes(b'two')
    after = _fingerprints()
    assert after[0] != before[0] and after[1] != before[1]
    monkeypatch.delenv('CUFLYNX_BIN')
    assert _fingerprints()[0] not in (before[0], after[0])
    ledger.shared_inputs.cache_clear()
