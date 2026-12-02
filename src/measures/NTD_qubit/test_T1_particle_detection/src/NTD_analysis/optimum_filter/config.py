"""Configuration file: what to read, how to analyse it, where to write, and free metadata.

Four sections, nothing else (unknown keys are an error, so a typo does not pass silently):
recording (how to read the data), analysis (every parameter), output_dir, metadata (free).

config_template.jsonc, next to this file, is the commented example: every key with what it does. It is JSON WITH
COMMENTS: `//` comments are allowed in any config and removed when it is read. Config.save writes plain JSON.

Two optional keys of "metadata" are used when reading: "offset_v" (volts of code 0, only for absolute voltages; every
analysis step removes the baseline anyway) and "header_bytes" (bytes to skip at the start of every file).
"""
from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Type, Union

import numpy as np

#: a file path, as a string or a pathlib.Path
PathLike = Union[str, Path]
#: analysis.segments: a list of file indices, one index, or "all"
Segments = Union[List[int], int, str]
#: the commented example config: every key with what it does (python -m optimum_filter template copies it)
TEMPLATE_PATH = Path(__file__).with_name("config_template.jsonc")


# ======================================================================================================= sections
@dataclass
class RecordingConfig:
    """How to READ the data."""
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
    N: int = 2048                        # window length [samples] for the noise windows AND the template (resolution rate/N)
    # ---- pre-trigger
    k: float = 5.0                       # threshold, in units of the noise sigma (height and prominence)
    sigma: str = "std"                   # how sigma is measured: "std" (simple) or "mad" (robust against pulses)
    window_s: float = 0.5                # local-baseline block [s]: long compared with a pulse, short compared with the drift
    distance_s: float = 0.2              # minimum time between two triggers [s]; of two closer pulses the larger is kept
    chunk_s: float = 300.0               # the stream is processed in chunks of this length [s]; sets the memory used
    sigma_window_s: Optional[float] = 5.0    # local sigma over this span (median of 0.5 s blocks); None: one per chunk
    max_width_ms: Optional[float] = 15.0     # drop triggers wider than this [ms] (slow noise humps); None: no cut
    # ---- noise layout
    margin_before: float = 1.0           # kept clear before every pulse, in units of ITS width (the rise is fast)
    margin_after: float = 5.0            # kept clear after every pulse, in units of ITS width (the tail is slow)
    n_std: float = 1.0                   # keep noise windows with std in mean +- n_std * std of all the window stds
    references: Dict[str, float] = field(default_factory=lambda: {"mains": 50.0, "pulse tube": 1.4})  # known sources [Hz] to name the noise lines
    two_sided: bool = True               # True: the band mean +- n_std * std; False: only std < mean + n_std * std
    # ---- speed
    n_workers: Optional[int] = 4         # threads for the pre-trigger chunks and the noise-window batches; None = all cores
    # ---- peak layout
    pre_fraction: float = 0.25           # where the pulse maximum sits in the window (0.25 = a quarter of the way in)
    quantiles: List[float] = field(default_factory=lambda: [0.1, 0.9])  # template from pulses between these amplitude quantiles
    keep_ms: Optional[List[float]] = field(default_factory=lambda: [10.0, 40.0])  # [before, after] the peak [ms]; zero outside; None = no cut
    refine: int = 1                      # passes of re-alignment of the pulses by cross-correlation with the template
    # ---- optimum filter
    info_fraction: float = 0.999         # filter band: the frequencies holding this fraction of |S|^2 / P_noise
    n_noise_check: int = 3000            # noise windows used to measure the resolution
    # ---- apply a saved filter
    filter_file: Optional[str] = None    # a filter saved with OptimumFilter.save (.npz): `run` loads it instead of
                                         # building one from the data (relative to the config file); None: build it
    search_ms: float = 2.0               # event amplitude = largest filter output within +- this of the event [ms]
    trigger_k: Optional[float] = 10.0    # triggers ON THE FILTERED SIGNAL: threshold in units of the local noise of the
                                         # filter output (dead time one window, mirror test for the noise); None: off


@dataclass
class Config:
    recording: RecordingConfig
    analysis: AnalysisConfig = field(default_factory=AnalysisConfig)
    output_dir: str = "results"                                                # where `run` writes (relative to the config)
    metadata: Dict[str, Any] = field(default_factory=dict)                     # free: channel, range, bits, origin, ...
    path: Optional[Path] = field(default=None, repr=False, compare=False)      # the file it was read from (not saved)

    # -------------------------------------------------------------------------------------------- reading
    @classmethod
    def load(cls, path: PathLike) -> Config:
        path = Path(path)
        d = json.loads(strip_comments(path.read_text()))
        unknown = set(d) - {"recording", "analysis", "output_dir", "metadata"}
        if unknown:
            raise KeyError(f"{path.name}: unknown sections {sorted(unknown)}")
        rec = _section(RecordingConfig, d.get("recording"), path.name, "recording")
        rec.files = [os.path.abspath(path.parent / f) for f in
                     ([rec.files] if isinstance(rec.files, str) else rec.files)]
        out = d.get("output_dir") or "results"
        out = os.path.abspath(path.parent / out)
        ana = _section(AnalysisConfig, d.get("analysis"), path.name, "analysis")
        if ana.filter_file:                                               # relative to the config file
            ana.filter_file = os.path.abspath(path.parent / ana.filter_file)
        return cls(rec, ana, out, d.get("metadata") or {}, path)

    # -------------------------------------------------------------------------------------------- writing
    def save(self, path: PathLike) -> Path:
        """Write the config as plain JSON (no comments: they are in config_template.jsonc). Paths are written relative
        to the file when the data is close by (a path climbing more than 4 folders stays absolute)."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        base = path.parent.resolve()
        rec = asdict(self.recording)
        rec["files"] = [_rel(f, base) for f in self.recording.files]
        ana = asdict(self.analysis)
        if ana.get("filter_file"):
            ana["filter_file"] = _rel(ana["filter_file"], base)
        d = dict(recording=rec, analysis=ana, output_dir=_rel(self.output_dir, base), metadata=self.metadata)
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
        """analysis.segments as a list of file indices ("all", one number or a list)."""
        seg, n = self.analysis.segments, len(self.recording.files)
        if seg == "all":
            out = list(range(n))
        elif isinstance(seg, int):
            out = [seg]
        elif isinstance(seg, (list, tuple)):
            out = list(seg)
        else:
            raise TypeError(f"analysis.segments must be a list, a number or \"all\", not {seg!r}")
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
