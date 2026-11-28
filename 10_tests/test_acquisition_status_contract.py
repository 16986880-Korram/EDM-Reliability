from __future__ import annotations
from pathlib import Path
import zipfile
import pandas as pd

from edm_reliability import acquire
from edm_reliability.utils import ensure_project_layout


def _valid_zip(path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(path, 'w') as z:
        z.writestr('dummy.txt', 'ok')


def test_core_acquisition_preserves_semantic_ok_status(tmp_path, monkeypatch):
    root = tmp_path / 'project'
    ensure_project_layout(root)
    monkeypatch.setenv('EDM_RELIABILITY_ROOT', str(root))

    reg = pd.DataFrame([{
        'source_id': 'D01_2024',
        'source_family': 'edm_detailed',
        'resource_name': '2024 Detailed EDM Start-Stop Data.zip',
        'official_url': 'https://example.invalid/file.zip',
        'acquisition_mode': 'direct',
    }])
    monkeypatch.setattr(acquire, 'registry', lambda: reg)
    monkeypatch.setattr(acquire, 'raw_manifest', lambda: pd.DataFrame())
    monkeypatch.setattr(acquire, '_import_existing_official_file', lambda *a, **k: None)

    def fake_download(url, dest, timeout=120, retries=4):
        _valid_zip(dest)
        return {'status': 'downloaded', 'path': str(dest), 'bytes': dest.stat().st_size, 'sha256': 'abc'}

    monkeypatch.setattr(acquire, '_download', fake_download)
    out = acquire.acquire_core_sources()
    assert out.loc[0, 'status'] == 'ok'
    assert out.loc[0, 'transfer_status'] == 'downloaded'
    assert out.loc[0, 'error'] == ''


def test_core_acquisition_import_existing_preserves_ok(tmp_path, monkeypatch):
    root = tmp_path / 'project'
    ensure_project_layout(root)
    monkeypatch.setenv('EDM_RELIABILITY_ROOT', str(root))

    reg = pd.DataFrame([{
        'source_id': 'D02_2024',
        'source_family': 'edm_annual',
        'resource_name': 'EDM_2024_Storm_Overflow_Annual_Return.zip',
        'official_url': 'https://example.invalid/annual.zip',
        'acquisition_mode': 'direct',
    }])
    monkeypatch.setattr(acquire, 'registry', lambda: reg)
    monkeypatch.setattr(acquire, 'raw_manifest', lambda: pd.DataFrame())

    def fake_import(filename, dest):
        _valid_zip(dest)
        return {'status': 'imported_existing_validated', 'path': str(dest), 'bytes': dest.stat().st_size, 'sha256': 'def'}

    monkeypatch.setattr(acquire, '_import_existing_official_file', fake_import)
    out = acquire.acquire_core_sources()
    assert out.loc[0, 'status'] == 'ok'
    assert out.loc[0, 'transfer_status'] == 'imported_existing_validated'


def test_hydrology_acquisition_preserves_ok_status(tmp_path, monkeypatch):
    root = tmp_path / 'project'
    ensure_project_layout(root)
    monkeypatch.setenv('EDM_RELIABILITY_ROOT', str(root))
    monkeypatch.setattr(acquire, 'raw_manifest', lambda: pd.DataFrame())

    def fake_download(url, dest, timeout=120, retries=4):
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text('dateTime,value\n2024-01-01T00:00:00Z,1.0\n')
        return {'status': 'downloaded', 'path': str(dest), 'bytes': dest.stat().st_size, 'sha256': 'ghi'}

    monkeypatch.setattr(acquire, '_download', fake_download)
    events = pd.DataFrame({
        'measure_uri': ['https://environment.data.gov.uk/hydrology/id/measures/M1'],
        'event_start': [pd.Timestamp('2024-01-10T12:00:00Z')],
    })
    out = acquire.acquire_hydrology_readings(events, lookback_days=1)
    assert set(out['status']) == {'ok'}
    assert set(out['transfer_status']) == {'downloaded'}


def test_daily_archive_acquisition_preserves_ok_status(tmp_path, monkeypatch):
    root = tmp_path / 'project'
    ensure_project_layout(root)
    monkeypatch.setenv('EDM_RELIABILITY_ROOT', str(root))
    monkeypatch.setattr(acquire, 'raw_manifest', lambda: pd.DataFrame())

    def fake_download(url, dest, timeout=120, retries=4):
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text('dateTime,value\n')
        return {'status': 'downloaded', 'path': str(dest), 'bytes': dest.stat().st_size, 'sha256': 'jkl'}

    monkeypatch.setattr(acquire, '_download', fake_download)
    from datetime import date
    out = acquire.acquire_daily_rainfall_archives(date(2024,1,1), date(2024,1,1))
    assert set(out['status']) == {'ok'}
    assert set(out['transfer_status']) == {'downloaded'}


def test_core_acquisition_reuses_destination_without_network(tmp_path, monkeypatch):
    root = tmp_path / 'project'
    ensure_project_layout(root)
    monkeypatch.setenv('EDM_RELIABILITY_ROOT', str(root))
    filename = '2025 Detailed EDM Start-Stop Data.zip'
    dest = root / '01_raw' / 'edm_detailed' / filename
    _valid_zip(dest)

    reg = pd.DataFrame([{
        'source_id': 'D01_2025',
        'source_family': 'edm_detailed',
        'resource_name': filename,
        'official_url': 'https://example.invalid/should-not-be-needed.zip',
        'acquisition_mode': 'direct',
    }])
    monkeypatch.setattr(acquire, 'registry', lambda: reg)
    monkeypatch.setattr(acquire, 'raw_manifest', lambda: pd.DataFrame())

    # Call the real _download: because dest is already a valid ZIP it must not touch the network.
    out = acquire.acquire_core_sources()
    assert out.loc[0, 'status'] == 'ok'
    assert out.loc[0, 'transfer_status'] == 'exists_validated'
    assert out.loc[0, 'error'] == ''


def test_import_existing_official_file_finds_sibling_project(tmp_path, monkeypatch):
    parent = tmp_path / 'content_like'
    root = parent / 'EDM_Reliability_CURRENT'
    old = parent / 'EDM_Reliability_PREVIOUS' / '01_raw' / 'edm_detailed'
    ensure_project_layout(root)
    monkeypatch.setenv('EDM_RELIABILITY_ROOT', str(root))
    filename = '2024 Detailed EDM Start-Stop Data.zip'
    src = old / filename
    _valid_zip(src)
    dest = root / '01_raw' / 'edm_detailed' / filename

    meta = acquire._import_existing_official_file(filename, dest)
    assert meta is not None
    assert meta['status'] == 'imported_existing_validated'
    assert dest.exists()
    acquire._validate_zip(dest)
    assert Path(meta['imported_from']).resolve() == src.resolve()


def test_phase_acquire_does_not_depend_on_hydrology_metadata(tmp_path, monkeypatch):
    from edm_reliability import pipeline
    root = tmp_path / 'project'
    ensure_project_layout(root)
    monkeypatch.setenv('EDM_RELIABILITY_ROOT', str(root))
    oklog = pd.DataFrame([{'source_id':'D01_2024','resource_name':'x.zip','status':'ok','transfer_status':'exists_validated','error':''}])
    monkeypatch.setattr(pipeline, 'acquire_core_sources', lambda: oklog)
    def should_not_run():
        raise AssertionError('Hydrology metadata must be deferred to rainfall phase')
    monkeypatch.setattr(pipeline, 'acquire_rainfall_station_metadata', should_not_run)
    out = pipeline.phase_acquire()
    assert out.equals(oklog)
    assert (root/'09_logs/rainfall_station_metadata_deferred.json').exists()
