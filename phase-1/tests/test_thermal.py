import json
import pytest
import thermal


@pytest.mark.parametrize("pressure", ["serious", "critical", "unknown"])
def test_wait_for_uninterrupted_cooling(tmp_path, monkeypatch, pressure):
    clock = [0.]
    monkeypatch.setattr(thermal.time, "monotonic", lambda: clock[0])
    monkeypatch.setattr(thermal.time, "sleep", lambda t: clock.__setitem__(0, clock[0]+t))
    readings = iter([pressure, "fair", "critical"] + ["nominal"]*13)
    guard = thermal.ThermalGuard(tmp_path, reader=lambda: next(readings))
    guard.check()
    records = [json.loads(line) for line in (tmp_path/"thermal.jsonl").read_text().splitlines()]
    assert all(r["paused"] for r in records[:-1]) and not records[-1]["paused"]
    assert guard.paused_seconds == clock[0] == 75
