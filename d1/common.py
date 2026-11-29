"""D1 shared session writer: keystroke timeline -> raw events -> states -> windows.

Uses the unchanged N10 pipeline (FeatureExtractorV2, WindowBuilder, the three
validators and the generator's CSV writers), so A_conf windows are produced
exactly like the training and A_final windows.
"""
from __future__ import annotations

import hashlib
import json
import os
from dataclasses import replace
from pathlib import Path

DEVICE_ID = "conf_kbd_001"


def sha256_file(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def timeline_to_events(session_id: str, strokes):
    """strokes: iterable of (vkey, press_ns, release_ns). Returns ordered RawKeyEvents."""
    from src.features.models import RawKeyEvent
    ev = []
    for vk, p, r in strokes:
        for ts, act in ((p, "down"), (r, "up")):
            ev.append(RawKeyEvent(session_id=session_id, raw_event_index=-1, timestamp_ns=int(ts),
                                  device_id_session_local=DEVICE_ID, make_code=int(vk), extended_flag=0,
                                  vkey=int(vk), message=0, action=act))
    ev.sort(key=lambda e: (e.timestamp_ns, 0 if e.action == "up" else 1, e.vkey))  # generator ordering
    return tuple(replace(e, raw_event_index=i) for i, e in enumerate(ev))


def write_session(out_root: Path, session_id: str, strokes, *, scenario: str, input_source: str,
                  metadata: dict, private_metadata: dict | None = None) -> dict:
    return write_events_session(out_root, session_id, timeline_to_events(session_id, strokes), scenario=scenario,
                                input_source=input_source, metadata=metadata, private_metadata=private_metadata)


def write_events_session(out_root: Path, session_id: str, events, *, scenario: str, input_source: str,
                         metadata: dict, private_metadata: dict | None = None) -> dict:
    from src.coevolution_v9.raw_attack_generator import _write_raw_csv, _write_state_csv
    from src.features.extractor import FeatureExtractorV2
    from src.features.schema import EXPECTED_SCHEMA_SHA256, FEATURE_SCHEMA_VERSION
    from src.features.validators import validate_raw_events, validate_states, validate_windows
    from src.features.window_builder import WindowBuilder, write_windows_csv

    result = FeatureExtractorV2().extract_states(events, participant_id="attack_synthetic", scenario=scenario,
                                                 input_source=input_source, label="attack")
    windows = WindowBuilder().build(result.states)
    reports = dict(raw=validate_raw_events(events), state=validate_states(result.states),
                   window=validate_windows(windows))
    bad = {k: r.issues[:3] for k, r in reports.items() if not r.ok}
    if bad:
        raise ValueError(f"{session_id}: validation failed {bad}")
    if not windows:
        raise ValueError(f"{session_id}: zero windows")
    d = Path(out_root) / session_id
    raw_p, state_p, win_p = d / "raw/raw.csv", d / "state/state.csv", d / "window/window.csv"
    _write_raw_csv(events, raw_p)
    _write_state_csv(result.states, state_p)
    write_windows_csv(windows, win_p)
    rec = dict(session_id=session_id, scenario=scenario, input_source=input_source,
               feature_schema_version=FEATURE_SCHEMA_VERSION, schema_hash=EXPECTED_SCHEMA_SHA256,
               raw_event_count=len(events), state_count=len(result.states), window_count=len(windows),
               quality_event_count=len(result.quality_events),
               incomplete_key_count=result.incomplete_key_count,
               raw_path=str(raw_p), raw_sha256=sha256_file(raw_p),
               window_path=str(win_p), window_sha256=sha256_file(win_p), **metadata)
    (d / "metadata.json").write_text(json.dumps(rec, indent=2) + "\n", encoding="utf-8")
    if private_metadata is not None:
        pp = d / "private_source.json"
        pp.write_text(json.dumps(private_metadata) + "\n", encoding="utf-8")
        os.chmod(pp, 0o600)
    return rec
