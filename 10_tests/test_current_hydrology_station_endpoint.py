import json
from pathlib import Path


def test_rainfall_station_metadata_uses_supported_view(tmp_path, monkeypatch):
    from edm_reliability import acquire

    monkeypatch.setattr(acquire, 'project_root', lambda: tmp_path)
    (tmp_path/'01_raw/hydrology').mkdir(parents=True, exist_ok=True)
    (tmp_path/'01_raw/_source_metadata').mkdir(parents=True, exist_ok=True)

    seen=[]
    def fake_download(url, dest, **kwargs):
        seen.append(url)
        payload={
            'meta': {'version': '2.1.1'},
            'items': [{
                '@id': 'https://environment.data.gov.uk/hydrology/id/stations/S1',
                'notation': 'S1', 'stationReference': 'S1',
                'lat': 52.0, 'long': -1.5,
                'measures': [{
                    '@id': 'https://environment.data.gov.uk/hydrology/id/measures/M1',
                    'parameter': 'rainfall', 'period': 900,
                    'observationType': {'label': 'Qualified'}, 'unitName': 'mm'
                }]
            }]
        }
        Path(dest).parent.mkdir(parents=True, exist_ok=True)
        Path(dest).write_text(json.dumps(payload), encoding='utf-8')
        return {'status':'downloaded','path':str(dest),'bytes':Path(dest).stat().st_size,'sha256':'x'}

    monkeypatch.setattr(acquire, '_download', fake_download)
    out=acquire.acquire_rainfall_station_metadata()
    assert out.exists()
    assert seen
    assert '_view=full' not in seen[0]
    assert '_view=default' in seen[0]
