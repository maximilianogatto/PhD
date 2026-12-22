"""Configuration file: what to read, how to analyse it, where to write, and free metadata.

Four sections, nothing else (unknown keys are an error, so a typo does not pass silently):
recording (how to read the data), analysis (every parameter), output_dir, build_dir, apply_dir, metadata (free).

config_template.jsonc, next to this file, is the commented example: every key with what it does. It is JSON WITH
COMMENTS: `//` comments are allowed in any config and removed when it is read. Config.save writes plain JSON.

Two optional keys of "metadata" are used when reading: "offset_v" (volts of code 0, only for absolute voltages; every
analysis step removes the baseline anyway) and "header_bytes" (bytes to skip at the start of every file).
"""
from __future__ import annotations

import json
import os
import re
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Type, Union

import numpy as np

#: a file path, as a string or a pathlib.Path
PathLike = Union[str, Path]
#: analysis.segments: "all", one index, a slice "0:10" (as Python: 0..9), or a list of indices and slices
Segments = Union[List[Union[int, str]], int, str]
#: the "analysis" section, grouped by the module each setting belongs to (keys outside a group: the general ones).
#: A config may also give any of them flat, directly in "analysis".
GROUPS: Dict[str, Tuple[str, ...]] = {
    "pretrigger": ("k", "sigma", "window_s", "distance_s", "chunk_s", "sigma_window_s", "max_width_ms"),  # pretrigger.py
    "noise": ("margin_before", "margin_after", "n_std", "two_sided", "references"),            # noise_layout_maker.py
    "template": ("min_snr", "n_best", "max_shape_dev", "refine"),             # pulse_fit.py, peak_layout_maker.py
    "filter": ("info_fraction", "n_noise_check"),                                                # optimum_filter.py
    "apply": ("trigger_k",),                                                             # optimum_filter.apply
}
#: the commented example config: every key with what it does (python -m optimum_filter template copies it)
TEMPLATE_PATH = Path(__file__).with_name("config_template.jsonc")


# ======================================================================================================= sections
@dataclass
class RecordingConfig:
    """How to READ the data: daq_run + channel (a DAQ long-run folder: the rest comes from its manifest), or files,
    rate, datatype and volts_per_code by hand."""
    daq_run: Union[str, List[str], None] = None     # a DAQ long-run folder (manifest.jsonl), relative to the config,
                                                    # or a list of folders, merged into one recording in that order
    channel: Optional[str] = None                   # its channel to analyse, e.g. "ai9"
    files: List[str] = field(default_factory=list)  # binary files, one per segment, in time order (relative to the config)
    rate: float = 1.0                               # samples per second
    datatype: str = "<u4"                           # numpy dtype with byte order: <u4 uint32, <u2 uint16, <i2 int16, <f4 float32
    volts_per_code: float = 1.0                     # volts per code step (1.0 if the data is already in volts)
    name: str = "recording"                         # label for printouts and plots


@dataclass
class AnalysisConfig:
    """Every parameter of the analysis. The same comments are in config_template.jsonc."""
    # ---- what to analyse
    segments: Segments = field(default_factory=lambda: [0])  # files of recording.files to analyse, each on its own: [0, 1, 2], 3 or "all"
    start_s: float = 0.0                 # analyse from this time in the segment [s]
    stop_s: Optional[float] = None       # ... to this time [s]; None (null) = the end of the segment
    window_ms: Optional[float] = None    # window length [ms] for the noise windows AND the template; sets N from the rate
    N: int = 2048                        # the same in samples (used when window_ms is not given)
    # ---- pre-trigger
    k: float = 5.0                       # threshold, in units of the noise sigma (height and prominence)
    sigma: str = "std"                   # how sigma is measured: "std" (simple) or "mad" (robust against pulses)
    window_s: float = 0.5                # local-baseline block [s]: long compared with a pulse, short compared with the drift
    distance_s: float = 0.2              # minimum time between two triggers [s]; of two closer pulses the larger is kept
    chunk_s: float = 100.0               # the stream is processed in chunks of this length [s]; sets the memory used
    sigma_window_s: Optional[float] = 5.0    # local sigma over this span (median of 0.5 s blocks); None: one per chunk
    max_width_ms: Optional[float] = 15.0     # drop triggers wider than this [ms] (slow noise humps); None: no cut
    # ---- noise layout
    margin_before: float = 1.0           # kept clear before every pulse, in units of ITS width (the rise is fast)
    margin_after: float = 5.0            # kept clear after every pulse, in units of ITS width (the tail is slow)
    n_std: float = 1.0                   # keep noise windows with std in mean +- n_std * std of all the window stds
    references: Dict[str, float] = field(default_factory=lambda: {"mains": 50.0, "pulse tube": 1.4})  # known sources [Hz] to name the noise lines
    two_sided: bool = True               # True: the band mean +- n_std * std; False: only std < mean + n_std * std
    # ---- speed
    n_workers: Optional[int] = 4         # parallel workers for every step (threads; processes for the pulse fits); None = all cores
    # ---- template: the best fitted pulses of all the segments
    min_snr: float = 20.0                # fit only events >= this x their local sigma (template candidates)
    n_best: int = 10                     # pulses in the template: the best of ALL the segments
    max_shape_dev: Optional[float] = 0.3     # drop fits whose rise/decay times deviate more than this from the median
    refine: int = 3                      # passes of re-alignment of the pulses by cross-correlation with the template
    bins: int = 150                      # histogram bins (log-spaced) of the figures
    # ---- optimum filter
    info_fraction: float = 0.999         # filter band: the frequencies holding this fraction of |S|^2 / P_noise
    n_noise_check: int = 3000            # noise windows used to measure the resolution
    # ---- apply
    trigger_k: float = 10.0              # triggers ON THE FILTERED SIGNAL: threshold in units of the local noise of the
                                         # filter output (dead time one window, mirror test for the noise)


@dataclass
class Config:
    recording: RecordingConfig
    analysis: AnalysisConfig = field(default_factory=AnalysisConfig)
    output_dir: str = "results"                                                # base of build_dir / apply_dir (relative to the config)
    metadata: Dict[str, Any] = field(default_factory=dict)                     # free: channel, range, bits, origin, ...
    path: Optional[Path] = field(default=None, repr=False, compare=False)      # the file it was read from (not saved)
    build_dir: Optional[str] = None      # `build` writes filter.npz, its log and figures here (None: <output_dir>/build)
    apply_dir: Optional[str] = None      # `apply` writes its results, log and figures here (None: <output_dir>/apply)

    # -------------------------------------------------------------------------------------------- reading
    @classmethod
    def load(cls, path: PathLike) -> Config:
        path = Path(path)
        d = json.loads(re.sub(r",(\s*[}\]])", r"\1", strip_comments(path.read_text())))   # a trailing comma is fine
        unknown = set(d) - {"recording", "analysis", "output_dir", "build_dir", "apply_dir", "metadata"}
        if unknown:
            raise KeyError(f"{path.name}: unknown sections {sorted(unknown)}")
        rec = _section(RecordingConfig, d.get("recording"), path.name, "recording")
        meta = d.get("metadata") or {}
        if rec.daq_run:                                                   # the DAQ manifest says how to read it
            from .daq import config_from_daq_runs
            if rec.files:
                raise ValueError(f"{path.name}: give recording.daq_run or recording.files, not both")
            if not rec.channel:
                raise ValueError(f"{path.name}: recording.daq_run needs recording.channel (e.g. \"ai9\")")
            runs = [os.path.abspath(path.parent / r) for r in ([rec.daq_run] if isinstance(rec.daq_run, str) else rec.daq_run)]
            rec.daq_run = runs[0] if isinstance(rec.daq_run, str) else runs
            daq = config_from_daq_runs(runs, channel=rec.channel)
            r = daq.recording
            rec.files, rec.rate, rec.datatype, rec.volts_per_code = r.files, r.rate, r.datatype, r.volts_per_code
            if rec.name == RecordingConfig.name:
                rec.name = r.name
            meta = {**daq.metadata, **meta}                                # what the config says wins
        else:
            rec.files = [os.path.abspath(path.parent / f) for f in
                         ([rec.files] if isinstance(rec.files, str) else rec.files)]
        out = d.get("output_dir") or "results"
        out = os.path.abspath(path.parent / out)
        flat = _flatten(d.get("analysis"), path.name)
        if "N" in flat and flat.get("window_ms") is not None:
            raise ValueError(f"{path.name}: give analysis.window_ms or analysis.N, not both")
        ana = _section(AnalysisConfig, flat, path.name, "analysis")
        if ana.window_ms is not None:
            ana.N = int(round(ana.window_ms * 1e-3 * rec.rate))
        dirs = {k: os.path.abspath(path.parent / d[k]) if d.get(k) else os.path.join(out, k.split("_")[0])
                for k in ("build_dir", "apply_dir")}
        return cls(rec, ana, out, meta, path, **dirs)

    # -------------------------------------------------------------------------------------------- writing
    def save(self, path: PathLike) -> Path:
        """Write the config as plain JSON (no comments: they are in config_template.jsonc). Paths are written relative
        to the file when the data is close by (a path climbing more than 4 folders stays absolute)."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        base = path.parent.resolve()
        rec = asdict(self.recording)
        if rec["daq_run"]:                                                # the manifest has the rest
            runs = rec["daq_run"]
            rec = dict(daq_run=_rel(runs, base) if isinstance(runs, str) else [_rel(r, base) for r in runs], channel=rec["channel"], name=rec["name"])
        else:
            del rec["daq_run"], rec["channel"]
            rec["files"] = [_rel(f, base) for f in self.recording.files]
        flat = asdict(self.analysis)
        flat.pop("N" if self.analysis.window_ms is not None else "window_ms")   # one of the two, as it was given
        ana = _grouped(flat)
        d = dict(recording=rec, analysis=ana, output_dir=_rel(self.output_dir, base), metadata=self.metadata)
        for k in ("build_dir", "apply_dir"):
            if getattr(self, k):
                d[k] = _rel(getattr(self, k), base)
        path.write_text(json.dumps(d, indent=2) + "\n")
        return path

    # -------------------------------------------------------------------------------------------- reading data
    @property
    def offset_v(self) -> float:
        return float(self.metadata.get("offset_v", 0.0))

    @property
    def header_bytes(self) -> int:
        return int(self.metadata.get("header_bytes", 0))

    def to_volts(self, codes: Union[np.ndarray, int, float]) -> np.ndarray:
        return self.offset_v + np.asarray(codes, dtype=np.float64) * self.recording.volts_per_code

    def n_samples(self) -> List[int]:
        """Samples in every file, from the file sizes (nothing is read)."""
        item = np.dtype(self.recording.datatype).itemsize
        return [(Path(f).stat().st_size - self.header_bytes) // item for f in self.recording.files]

    def validate(self) -> None:
        r = self.recording
        np.dtype(r.datatype)                                                  # raises on a bad dtype string
        if r.rate <= 0:
            raise ValueError("recording.rate must be positive")
        if not r.files:
            raise ValueError("recording.files is empty")
        missing = [f for f in r.files if not Path(f).exists()]
        if missing:
            raise FileNotFoundError(f"data files not found: {missing}")
        item = np.dtype(r.datatype).itemsize
        for f in r.files:
            if (Path(f).stat().st_size - self.header_bytes) % item:
                raise ValueError(f"{f}: not a whole number of {r.datatype} samples after {self.header_bytes} header bytes")
        self.segment_list()                                                   # raises on a bad selection

    def segment_list(self) -> List[int]:
        """analysis.segments as a list of file indices: "all", one number, a slice "0:10" / "::2" / "-3:" (as
        Python: "0:10" = 0..9), or a list of numbers and slices, e.g. [0, "5:8"] = [0, 5, 6, 7]."""
        seg, n = self.analysis.segments, len(self.recording.files)

        def one(x: Any) -> List[int]:
            if x == "all":
                return list(range(n))
            if isinstance(x, str) and ":" in x:
                parts = x.strip("[] ").split(":")                          # "[0:20]" works as "0:20"
                if len(parts) > 3:
                    raise ValueError(f"analysis.segments: {x!r} is not a slice like \"0:10\" or \"0:10:2\"")
                return list(range(n))[slice(*(int(p) if p.strip() else None for p in parts))]
            if isinstance(x, int):
                return [x]
            raise TypeError(f"analysis.segments: {x!r} is not \"all\", a number or a slice like \"0:10\"")

        out = [i for x in (seg if isinstance(seg, (list, tuple)) else [seg]) for i in one(x)]
        bad = [i for i in out if not (isinstance(i, int) and 0 <= i < n)]
        if bad or not out:
            raise IndexError(f"analysis.segments = {seg!r}: there are {n} file(s), indices 0..{n - 1}")
        return out


def scale_from_range(v_min: float, v_max: float, bits: int, signed: bool = False) -> Tuple[float, float]:
    """(volts_per_code, offset_v) for an ADC range: code 0 = v_min and 2**bits - 1 = v_max (offset binary), or
    codes centred on 0 if signed (code -2**(bits-1) = v_min)."""
    vpc = (v_max - v_min) / (2 ** bits - 1)
    return vpc, (v_min + 2 ** (bits - 1) * vpc if signed else v_min)


# ======================================================================================================= helpers
def _section(cls: Type, d: Optional[Dict[str, Any]], fname: str, what: str) -> Any:
    d = dict(d or {})
    unknown = set(d) - {f.name for f in fields(cls)}
    if unknown:
        raise KeyError(f"{fname}: unknown keys in '{what}': {sorted(unknown)}")
    return cls(**d)


def _flatten(d: Optional[Dict[str, Any]], fname: str) -> Dict[str, Any]:
    """The "analysis" section with its groups (GROUPS) opened: one flat dict of settings."""
    flat: Dict[str, Any] = {}
    for key, value in (d or {}).items():
        items = value.items() if key in GROUPS else [(key, value)]
        if key in GROUPS and not isinstance(value, dict):
            raise TypeError(f"{fname}: analysis.{key} must be a {{...}} group of settings")
        for k, v in items:
            if key in GROUPS and k not in GROUPS[key]:
                home = next((g for g, ks in GROUPS.items() if k in ks), None)
                raise KeyError(f"{fname}: analysis.{key}.{k} is not a {key} setting"
                               + (f" (it belongs in analysis.{home})" if home else ""))
            if k in flat:
                raise KeyError(f"{fname}: analysis.{k} is given twice")
            flat[k] = v
    return flat


def _grouped(flat: Dict[str, Any]) -> Dict[str, Any]:
    """The flat analysis settings, grouped as GROUPS (the general ones first)."""
    grouped = {k: v for k, v in flat.items() if not any(k in ks for ks in GROUPS.values())}
    grouped.update({g: {k: flat[k] for k in ks} for g, ks in GROUPS.items()})
    return grouped


def _rel(p: PathLike, base: PathLike) -> str:
    """Absolute path -> relative to base (if close by). A relative path is kept as written: it is already relative to
    the config file."""
    if not os.path.isabs(p):
        return str(p)
    r = os.path.relpath(p, base)
    return r if r.count("..") <= 4 else str(Path(p).resolve())


def strip_comments(text: str) -> str:
    """Remove // and /* */ comments, leaving anything inside strings alone."""
    out, i, n, in_str = [], 0, len(text), False
    while i < n:
        c = text[i]
        if in_str:
            out.append(c)
            if c == "\\" and i + 1 < n:
                out.append(text[i + 1]); i += 1
            elif c == '"':
                in_str = False
        elif c == '"':
            in_str = True; out.append(c)
        elif text.startswith("//", i):
            while i < n and text[i] != "\n":
                i += 1
            continue
        elif text.startswith("/*", i):
            i = text.find("*/", i + 2)
            i = n if i < 0 else i + 2
            continue
        else:
            out.append(c)
        i += 1
    return "".join(out)
