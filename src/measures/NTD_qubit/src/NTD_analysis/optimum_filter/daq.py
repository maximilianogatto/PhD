"""Adapter for the USB-6289 long-run folders: manifest.jsonl + one binary file per channel and hour.

This is the ONLY module that knows the DAQ format, and it does not import the DAQ driver: it reads the manifest
(plain JSON lines) and returns a Config. Everything else works from that config, so data from any other instrument
only needs its own small adapter, or a config written by hand (python -m optimum_filter template ...).

    cfg = config_from_daq_run("../../data/test_NTD/test_16h_NTD_uint32_2KHz", channel="ai9")
    cfg.save("configs/manel_source.jsonc")

What goes where:
    recording  files, rate, datatype, volts_per_code, name      (all that is needed to read the data)
    metadata   channel, offset_v, the ADC range and bits, the run folder, the DAQ hour of every file and its start sample,
               the start time, DAQmx's calibration polynomial                 (kept with the data, not needed to read it)
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

from .config import Config, PathLike, RecordingConfig, scale_from_range

#: sample formats written by the driver (drivers/DAQ/NIUSB-6289_v2/_constants.py): numpy dtype and code convention
DAQ_FORMATS: Dict[str, Dict[str, Any]] = {
    "uint32":  dict(datatype="<u4", signed=False, suffix=".u32"),   # 18-bit offset-binary codes (bits from the manifest)
    "uint16":  dict(datatype="<u2", signed=False, suffix=".u16"),   # 16-bit offset binary
    "int16":   dict(datatype="<i2", signed=True, suffix=".i16"),    # 16-bit, centred on 0
    "float32": dict(datatype="<f4", signed=None, suffix=".f32"),    # already volts
}


def read_manifest(run_dir: PathLike) -> List[Dict[str, Any]]:
    """All the lines of manifest.jsonl, as dicts."""
    path = Path(run_dir) / "manifest.jsonl"
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def config_from_daq_run(run_dir: PathLike, channel: str = "ai9", segments: Optional[Sequence[int]] = None,
                        name: Optional[str] = None,
                        output_dir: str = "results") -> Config:
    """Config for one channel of a DAQ long run.

    segments    indices of the hourly files to include (None = all, in time order)
    output_dir  where `run` will write (relative to the config file once it is saved)
    """
    run_dir = Path(run_dir).resolve()
    manifest = read_manifest(run_dir)
    header = next(e for e in manifest if e.get("event") == "start")
    daq_type = header.get("datatype", "float32")
    if daq_type not in DAQ_FORMATS:
        raise ValueError(f"unknown DAQ datatype {daq_type!r}")
    fmt = DAQ_FORMATS[daq_type]

    entries = sorted((e for e in manifest if "file" in e and e.get("channel") == channel), key=lambda e: e["index"])
    # a file still open when the run died (crash, power cut) has no manifest line yet: found by name
    known = {e["index"] for e in entries}
    for path in sorted(run_dir.glob(f"seg_*_{channel}_*{fmt['suffix']}")):
        index = int(path.name.split("_")[1])
        if index not in known:
            prev = entries[-1] if entries else None
            entries.append(dict(file=path.name, index=index,
                                start_sample=(prev["start_sample"] + prev["n"]) if prev and "n" in prev else None))
            print(f"[daq] {path.name}: no manifest line (the run did not close it), included from its size")
    entries.sort(key=lambda e: e["index"])
    if segments is not None:
        entries = [e for e in entries if e["index"] in set(segments)]
    if not entries:
        raise ValueError(f"{run_dir.name}: no files for channel {channel!r} (segments {segments})")

    sc = header["scaling"][channel]
    if daq_type == "float32":
        vpc, offset, bits = 1.0, 0.0, None
    else:
        bits = int(sc.get("bits", 18)) if daq_type == "uint32" else 16
        c = sc.get("scaling_coeff")
        if c:
            # DAQmx's calibration polynomial (ascending powers) on its signed raw code of adc_bits; the real span is
            # ~5 % wider than the nominal range (code 100000: 4.006 V, not 3.815). Linear part only: c2, c3 ~0.1 mV.
            adc = int(sc.get("bits", 18))
            half, step = 2 ** (adc - 1), 2 ** (adc - 16)
            a, b = {"uint32": (1, -half), "int16": (step, 0), "uint16": (step, -half)}[daq_type]   # raw = a code + b
            vpc, offset = c[1] * a, c[0] + c[1] * b
        else:
            vpc, offset = scale_from_range(sc["v_min_actual"], sc["v_max_actual"], bits, fmt["signed"])

    recording = RecordingConfig(files=[str(run_dir / e["file"]) for e in entries], rate=float(header["nominal_rate"]),
                                datatype=fmt["datatype"], volts_per_code=vpc, name=name or run_dir.name)
    metadata = dict(
        channel=channel, offset_v=offset,
        v_min=sc.get("v_min_actual"), v_max=sc.get("v_max_actual"), bits=bits, signed=fmt["signed"],
        source="USB-6289 long run", run_dir=str(run_dir), daq_datatype=daq_type,
        daq_segment_index=[e["index"] for e in entries],    # DAQ hour of each file (recording.files[i] = hour [i])
        start_samples=[e.get("start_sample") for e in entries],
        start_wall=header.get("wall"), scaling_coeff=sc.get("scaling_coeff"))
    return Config(recording, output_dir=output_dir, metadata=metadata)


def config_from_daq_runs(run_dirs: Sequence[PathLike], channel: str = "ai9", name: Optional[str] = None) -> Config:
    """Several DAQ long runs (e.g. two measurement folders) as ONE recording: the files of the first run, then those
    of the second, ... (segments renumbered 0, 1, 2, ...). The runs must share the rate, the data type and the
    code -> volt conversion, else the heights would not compare."""
    parts = [config_from_daq_run(r, channel=channel) for r in run_dirs]
    if not parts:
        raise ValueError("no DAQ run folders given")
    first = parts[0]
    for p in parts[1:]:
        a, b = first.recording, p.recording
        if (a.datatype != b.datatype or not np.isclose(a.rate, b.rate) or not np.isclose(a.volts_per_code, b.volts_per_code)
                or not np.isclose(first.offset_v, p.offset_v)):
            raise ValueError(f"cannot merge {b.name} ({b.rate:,.1f} S/s, {b.datatype}, {b.volts_per_code * 1e6:.3f} uV/code, "
                             f"{p.offset_v:+g} V) with {a.name} ({a.rate:,.1f} S/s, {a.datatype}, "
                             f"{a.volts_per_code * 1e6:.3f} uV/code, {first.offset_v:+g} V)")
    if len(parts) == 1:
        return first
    meta = dict(first.metadata)
    for k in ("daq_segment_index", "start_samples"):                 # one entry per file
        meta[k] = [x for p in parts for x in p.metadata[k]]
    meta["run_dir"] = [p.metadata["run_dir"] for p in parts]
    meta["run_of_file"] = [i for i, p in enumerate(parts) for _ in p.recording.files]   # which folder each file is from
    meta["start_wall"] = [p.metadata.get("start_wall") for p in parts]
    rec = RecordingConfig(files=[f for p in parts for f in p.recording.files], rate=first.recording.rate,
                          datatype=first.recording.datatype, volts_per_code=first.recording.volts_per_code,
                          name=name or " + ".join(p.recording.name for p in parts))
    return Config(rec, metadata=meta)
