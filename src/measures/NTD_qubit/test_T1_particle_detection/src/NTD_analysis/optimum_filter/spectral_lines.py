"""Spectral lines of the noise and where they come from.

A line in the noise spectrum is a sine hidden in the noise (mains, a vibration, a pump...). Two checks tell where it
comes from, given REFERENCE frequencies of the known sources, e.g. {"mains": 50.0, "pulse tube": 1.4}:

  1. harmonic:   the line sits on a multiple of a reference (100 Hz = mains x 2). Only tested when a coincidence
                 is unlikely: a random frequency falls within one step df of SOME multiple of `ref` with probability
                 2 df / ref, so references below 20 df (chance > 10%) are skipped. With 0.2 Hz steps every 3rd line
                 would otherwise be "pulse tube x 300".
  2. modulation: the line's AMPLITUDE beats at a reference frequency. A pulse tube shakes the cryostat ~1.4 times per
                 second, so a vibration line excited by it grows and shrinks 1.4 times per second, even though the
                 line itself is at hundreds of Hz. Measured on a continuous stretch of the recording:
                     band-pass around the line -> envelope |hilbert| -> spectrum of the envelope (0.1..10 Hz)
                 A sharp peak in that spectrum at a reference (or its harmonics) names the source.

    mod = line_modulation(rec, 1113.4, references={"pulse tube": 1.4})
    mod.strongest_Hz, mod.depth, mod.ref_ratio          # 1.40 Hz, 0.56, {"pulse tube": 12.3}
    plot_line_modulation([mod, ...])                    # the envelope spectra, references marked
    f, p = slow_psd(rec, duration_s=600)                # 0.05 Hz resolution: the slow lines (5.8 Hz, ...)

Everything here works on raw codes and converts to volts only for the result (V, V^2/Hz).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Dict, List, Optional, Tuple

import numpy as np
from scipy.signal import butter, find_peaks, resample_poly, sosfiltfilt, welch

if TYPE_CHECKING:                                   # only for the type hints: no import at run time
    from .recording import Segment, SegmentLike

#: default reference frequencies [Hz]; CHECK the pulse-tube frequency on its controller
REFERENCES: Dict[str, float] = {"mains": 50.0, "pulse tube": 1.4}


def find_lines(freq: np.ndarray, psd: np.ndarray, prominence: float = 1.0) -> Tuple[np.ndarray, np.ndarray]:
    """Indices of the lines in a PSD (DC excluded: indices into freq/psd) and their prominence in decades of power,
    strongest line first. find_peaks on log10(psd): prominence 1.0 = 10x above the surroundings in power."""
    pk, props = find_peaks(np.log10(psd[1:]), prominence=prominence)
    order = np.argsort(psd[1:][pk])[::-1]
    return pk[order] + 1, props["prominences"][order]


def harmonic_of(f: float, df: float, references: Dict[str, float]) -> str:
    """'mains x 2' if f is within one step (df) of a multiple of a reference; '' if none. References smaller than
    20 df are skipped: a random frequency would match one of their multiples more than 10% of the time."""
    for name, ref in references.items():
        if ref < 20 * df:
            continue
        h = int(round(f / ref))
        if h >= 1 and abs(f - h * ref) <= df:
            return f"{name} x {h}"
    return ""


@dataclass
class LineModulation:
    """How the amplitude of one line changes in time (see line_modulation)."""
    f0: float                       # the line [Hz]
    freq: np.ndarray                # modulation frequencies [Hz]
    psd: np.ndarray                 # spectrum of the envelope (normalised to its maximum)
    depth: float                    # std / mean of the envelope: 0 = steady line, 0.5 = varies by +-50%
    strongest_Hz: float             # modulation frequency with the most power
    ref_ratio: Dict[str, float] = field(default_factory=dict)   # per reference: envelope peak / local median there
    valid_Hz: float = 10.0          # fastest modulation this measurement can see (half-width of the band-pass)

    def match(self, min_ratio: float = 3.0) -> str:
        """The reference that modulates this line, e.g. 'pulse tube (12x)'; '' if none stands min_ratio above."""
        if not self.ref_ratio:
            return ""
        name, r = max(self.ref_ratio.items(), key=lambda kv: kv[1])
        return f"{name} ({r:.0f}x)" if r >= min_ratio else ""


def _span(rec: Segment, start_s: Optional[float], duration_s: float) -> Tuple[int, int]:
    """(start, n) of a continuous stretch: from the middle of the recording if start_s is None."""
    n = min(rec.n_samples, rec.s2n(duration_s))
    start = (rec.n_samples - n) // 2 if start_s is None else min(rec.s2n(start_s), rec.n_samples - n)
    return start, n


def _stretch(rec: Segment, start_s: Optional[float], duration_s: float) -> np.ndarray:
    """A continuous stretch in volts, mean removed."""
    start, n = _span(rec, start_s, duration_s)
    x = rec.window(start, n, volts=True)
    return x - x.mean()


def envelope(rec: Segment, f0: float, half: float, start: int, n: int, decim: int = 100,
             block_s: float = 10.0) -> np.ndarray:
    """Amplitude envelope of the line at f0 (its content within f0 +- half), at rate / decim, streaming the data.

    Complex demodulation, block by block: multiply by exp(-2 pi i f0 t), which moves the line to 0 Hz; decimate by
    `decim` with an anti-alias FIR (resample_poly); then low-pass the slow complex signal at `half` and take |z|.
    That is the same envelope as a band-pass f0 +- half followed by |hilbert|, but only one block of ~block_s
    seconds (a few MB) is in memory at a time, instead of several copies of the whole stretch.
    Each block is read with a margin on both sides, so the filter has no edge effects where the blocks meet."""
    fs = rec.rate
    pad = 40 * decim                                              # > half the FIR of resample_poly(1, decim)
    blk = max(decim, int(block_s * fs) // decim * decim)
    n -= n % decim
    w = 2j * np.pi * f0 / fs
    offset = float(np.mean(rec.codes[start:start + n:97], dtype=np.float64)) * rec.volts_per_code   # ONE mean for all
    parts = []
    for b0 in range(0, n, blk):
        m = min(blk, n - b0)
        lo = max(0, start + b0 - pad)
        hi = min(rec.n_samples, start + b0 + m + pad)
        lo = start + b0 - (start + b0 - lo) // decim * decim     # keep the margins whole multiples of decim
        hi = start + b0 + m + (hi - start - b0 - m) // decim * decim
        x = rec.window(lo, hi - lo, volts=True)
        z = resample_poly((x - offset) * np.exp(-w * np.arange(lo, hi)), 1, decim)
        i0 = (start + b0 - lo) // decim
        parts.append(z[i0:i0 + m // decim])
    z = np.concatenate(parts)
    sos = butter(4, half, btype="low", fs=fs / decim, output="sos")
    return np.abs(sosfiltfilt(sos, z))


def line_modulation(rec: SegmentLike, f0: float, references: Optional[Dict[str, float]] = None,
                    start_s: Optional[float] = None, duration_s: float = 300.0, fmax: float = 10.0) -> LineModulation:
    """Envelope spectrum of the line at f0 on `duration_s` of continuous data (default: the middle of the recording).

    The envelope keeps f0 +- min(fmax + 2, 0.4 f0) Hz (see envelope(): complex demodulation, streamed, a few MB).
    A modulation faster than that half-width is cut, so the envelope spectrum is kept only up to
    valid_Hz = min(fmax, 0.9 * half-width): for a 5.8 Hz line that is 2.1 Hz, for lines above 30 Hz the full fmax.
    The envelope is at rate/100 and its spectrum is taken with 40 s segments (0.025 Hz resolution). For every
    reference below valid_Hz, ref_ratio is the envelope power at the reference (or its 2nd/3rd harmonic, whichever
    stands highest) over the median around it: a sharp, isolated modulation gives a large ratio."""
    from .recording import as_segment
    rec = as_segment(rec)
    references = REFERENCES if references is None else references
    half = min(fmax + 2.0, 0.4 * f0)
    start, n = _span(rec, start_s, duration_s)
    env = envelope(rec, f0, half, start, n)
    fe = rec.rate / 100
    f, p = welch(env - env.mean(), fs=fe, nperseg=min(len(env), int(40 * fe)))
    valid = min(fmax, 0.9 * half)                                 # the filter cuts modulations faster than ~half
    m = (f > 0.1) & (f <= valid)
    f, p = f[m], p[m]
    ratios = {}
    for name, ref in references.items():
        if not 0.1 < ref <= valid - 0.5:
            continue
        best = 0.0
        for h in (h for h in (1, 2, 3) if h * ref <= valid - 0.5):    # a pulse tube often shows at 2x or 3x too
            k = int(np.argmin(np.abs(f - h * ref)))
            near = (np.abs(f - h * ref) < 0.5) & (np.abs(f - h * ref) > 0.08)
            if near.sum() >= 3:
                best = max(best, float(p[max(0, k - 1):k + 2].max() / np.median(p[near])))
        ratios[name] = best
    return LineModulation(float(f0), f, p / p.max(), float(env.std() / env.mean()), float(f[np.argmax(p)]), ratios,
                          float(valid))


def slow_psd(rec: SegmentLike, start_s: Optional[float] = None, duration_s: float = 600.0,
             resolution: float = 0.05) -> Tuple[np.ndarray, np.ndarray]:
    """PSD [V^2/Hz] of a continuous stretch with fine resolution (default 0.05 Hz = 20 s segments), for the slow
    part of the noise: pulse-tube comb (1.4, 2.8 ... Hz), slow mechanical lines. Pulses in the stretch are not
    removed: they are rare and broadband, the lines stand out anyway."""
    from .recording import as_segment
    rec = as_segment(rec)
    x = _stretch(rec, start_s, duration_s)
    return welch(x, fs=rec.rate, nperseg=min(len(x), int(rec.rate / resolution)), detrend="linear")


def modulations(rec: SegmentLike, freqs: List[float], references: Optional[Dict[str, float]] = None,
                start_s: Optional[float] = None, duration_s: float = 300.0) -> List[LineModulation]:
    """line_modulation for several lines (each streams the data, a few MB at a time)."""
    from .recording import as_segment
    rec = as_segment(rec)
    return [line_modulation(rec, f0, references, start_s, duration_s) for f0 in freqs]
