"""Pre-trigger + optimum-filter results of one measurement in ONE .h5 file, so the next analyses load them instead of
running the pre-trigger and the filter again.

    ev = pretrigger.run(rec)
    res = of.apply(rec, events=ev)
    save_results("results/free_72h.h5", rec, ev, res, of, filter_file=path2filter, note="...")

    r = load_results("results/free_72h.h5")
    r.pretrigger, r.events_of, r.triggers        # = ev, res.events(), res.triggers()   (SegmentEvents)
    r.recording                                  # for the code -> mV scale and the hours (the raw data if reachable)
    r.optimum_filter()                           # the filter, rebuilt
    r.plot()                                     # pre-trigger heights, filtered heights, raw vs filtered

Layout (heights and sigmas in ADC codes, positions in samples of their segment):
    /pretrigger/events      (N, 6)  segment, peak, left, right, width, height      the raw-signal search
    /pretrigger/sigma       (N,)    local noise sigma at each event
    /pretrigger/filter_height (N,)  the filter amplitude of each of these events   (res.events())
    /pretrigger/mirror      (K, 3)  segment, peak, height                          same search on -signal (noise)
    /pretrigger/chunks      (C, 4)  segment, start, stop, sigma                    for Events.view()
    /filtered/events        (M, 6)  segment, peak, left, right, width, height      search on the filtered signal
                                    (no width there: left = right = peak, width = 0)
    /filtered/sigma         (M,)    local sigma of the filter output at each trigger
    /filtered/mirror        (L, 3)  segment, peak, height
    /metadata               attrs: name, rate, scale (volts_per_code), offset_v, dtype, segments, n_samples,
                            path2file (one per segment), file_offset, created, + your own (save_results(**metadata))
    /filter                 template, noise_psd, H, segment_sigma [V]; attrs: k, info_fraction, f_min, norm,
                            sigma_measured, filter_file, metadata
"""
from __future__ import annotations

import datetime
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Union

import h5py
import numpy as np

from .optimum_filter import OptimumFilter
from .pretrigger import Events, SegmentEvents
from .recording import Recording

COLUMNS = ["segment", "peak", "left", "right", "width", "height"]


def _tables(events: SegmentEvents):
    """SegmentEvents -> (events (N, 6), sigma (N,), mirror (K, 3), chunks (C, 4))."""
    rows, sig, mir, chk = [], [], [], []
    for s, e in zip(events.segments, events):
        rows.append(np.column_stack([np.full(len(e), s), e.peaks, e.left, e.right, e.widths, e.heights]))
        sig.append(np.asarray(e.sigma, dtype=float))
        mir.append(np.column_stack([np.full(len(e.false_peaks), s), e.false_peaks, e.false_heights]))
        c = np.asarray(e.chunks, dtype=float).reshape(-1, 3)
        chk.append(np.column_stack([np.full(len(c), s), c]))
    cat = lambda xs, w: np.concatenate(xs).astype(float) if xs else np.zeros((0, w))
    return cat(rows, 6), (np.concatenate(sig) if sig else np.zeros(0)), cat(mir, 3), cat(chk, 4)


def _put(g: h5py.Group, name: str, data: np.ndarray, **attrs: Any) -> None:
    d = g.create_dataset(name, data=data, compression="gzip")
    for k, v in attrs.items():
        d.attrs[k] = v


def save_results(path: Union[str, Path], rec: Recording, events: SegmentEvents, res: Any, of: OptimumFilter,
                 filter_file: Union[str, Path, None] = None, **metadata: Any) -> Path:
    """Write the pre-trigger `events`, the filter results `res` (= of.apply(rec, events=events)) and the filter `of`
    of recording `rec` to one .h5 file. metadata: anything else to keep (strings, numbers, lists)."""
    path = Path(path).with_suffix(".h5")
    path.parent.mkdir(parents=True, exist_ok=True)
    trig, ev_of = res.triggers(), res.events()
    if list(events.segments) != list(trig.segments):
        raise ValueError(f"events of segments {events.segments}, filter results of segments {trig.segments}")
    segs = list(events.segments)
    seg_objs = [rec.segment(s) for s in segs]
    with h5py.File(path, "w") as f:
        m = f.create_group("metadata")
        m.attrs.update(name=rec.name, rate=rec.rate, scale=rec.volts_per_code, offset_v=rec.offset_v,
                       dtype=rec.dtype.str, segments=np.array(segs, dtype=np.int64),
                       n_samples=np.array([s.n_samples for s in seg_objs], dtype=np.int64),
                       path2file=json.dumps([str(Path(s.file).resolve()) if s.file else "" for s in seg_objs]),
                       file_offset=np.array([int(getattr(s.codes, "offset", 0)) for s in seg_objs], dtype=np.int64),
                       created=datetime.datetime.now().isoformat(timespec="seconds"),
                       user=json.dumps(metadata, default=str))
        p = f.create_group("pretrigger")
        tab, sig, mir, chk = _tables(events)
        _put(p, "events", tab, columns=COLUMNS, units="segment, samples x4, codes")
        _put(p, "sigma", sig, units="codes")
        _put(p, "filter_height", np.concatenate([e.heights for e in ev_of]) if len(ev_of) else np.zeros(0),
             units="codes", what="optimum-filter amplitude of each pre-trigger event (NaN: too close to an edge)")
        _put(p, "mirror", mir, columns=["segment", "peak", "height"])
        _put(p, "chunks", chk, columns=["segment", "start", "stop", "sigma"])
        p.attrs["params"] = json.dumps(events[0].params if len(events) else {}, default=str)
        q = f.create_group("filtered")
        tab, sig, mir, _ = _tables(trig)
        _put(q, "events", tab, columns=COLUMNS, units="segment, samples x4, codes")
        _put(q, "sigma", sig, units="codes")
        _put(q, "mirror", mir, columns=["segment", "peak", "height"])
        g = f.create_group("filter")
        _put(g, "template", of.template)
        _put(g, "noise_psd", of.P, units="V^2/Hz")
        _put(g, "H", of.H)
        _put(g, "segment_sigma", np.asarray(res.sigma, dtype=float), units="V", what="resolution of each segment")
        g.attrs.update(k=float(res[0].k) if len(res) else np.nan, rate=of.rate, info_fraction=of.info_fraction,
                       f_min=of.f_min, norm=of.norm, sigma_measured=of.sigma_measured,
                       n_template=int(of.n_template), filter_file=str(filter_file or ""),
                       metadata=json.dumps(of.metadata, default=str))
    print(f"[results] saved {path.name}: {events.n_events} pre-trigger events, {trig.n_events} filter triggers, "
          f"{len(segs)} segments, {path.stat().st_size / 1e6:.1f} MB")
    return path


def _events(tab: np.ndarray, sig: np.ndarray, mir: np.ndarray, chk: np.ndarray, segs: List[int], rate: float,
            params: Dict[str, Any]) -> SegmentEvents:
    out = []
    for s in segs:
        i, j, c = tab[:, 0] == s, mir[:, 0] == s, chk[:, 0] == s
        t = tab[i]
        out.append(Events(t[:, 1].astype(np.int64), t[:, 5], t[:, 4], t[:, 2], t[:, 3], sig[i], rate, int(j.sum()),
                          dict(params), mir[j, 1].astype(np.int64), mir[j, 2], chk[c, 1:]))
    return SegmentEvents(out, segs)


@dataclass
class StoredResults:
    """What load_results gives back (see the module docstring)."""
    path: Path
    meta: Dict[str, Any]
    pretrigger: SegmentEvents
    events_of: SegmentEvents
    triggers: SegmentEvents
    filter_info: Dict[str, Any]
    _rec: Any = None

    @property
    def recording(self) -> Recording:
        """The Recording: the raw data if its files are reachable (memory-mapped, as before), else a stand-in with
        the right scale and lengths and NO data (enough for every histogram; not for looking at pulses)."""
        if self._rec is None:
            m, files = self.meta, self.meta["path2file"]
            dt, n = np.dtype(m["dtype"]), m["n_samples"]
            raw = all(fl and Path(fl).exists() for fl in files)
            arrays = [np.memmap(fl, dtype=dt, mode="r", offset=int(o), shape=(int(k),)) if raw else
                      np.broadcast_to(np.zeros(1, dtype=dt), (int(k),))      # no memory: only the length counts
                      for fl, o, k in zip(files, m["file_offset"], n)]
            rec = Recording(arrays, rate=m["rate"], volts_per_code=m["scale"], offset_v=m["offset_v"],
                            name=m["name"], verbose=False)
            rec.segments = {s: seg for s, seg in zip(m["segments"], rec.segments.values())}   # original numbers
            for s, fl in zip(m["segments"], files):
                rec.segments[s].index, rec.segments[s].file = int(s), fl or None
            if not raw:
                print(f"[results] raw data of {m['name']} not found: the recording has the scale and the hours but "
                      f"no samples (histograms only)")
            self._rec = rec
        return self._rec

    def optimum_filter(self) -> OptimumFilter:
        """The filter, rebuilt from its template and noise PSD, checked against the stored H."""
        fi = self.filter_info
        of = OptimumFilter(fi["template"], fi["noise_psd"], fi["rate"], fi["info_fraction"], fi["f_min"], verbose=False)
        if not (np.allclose(of.H, fi["H"], rtol=1e-9, atol=0) and np.isclose(of.norm, fi["norm"], rtol=1e-9)):
            raise ValueError(f"{self.path.name}: rebuilding the filter does not give the stored one (filter code "
                             f"changed since it was saved)")
        of.sigma_measured, of.metadata = fi["sigma_measured"], json.loads(fi["metadata"])
        of.n_template = int(fi["n_template"])
        return of

    def plot(self, bins: int = 60) -> List[Any]:
        """Pre-trigger heights, filtered heights, and raw vs filtered on the same bins."""
        import matplotlib.pyplot as plt
        from .plots import plot_heights, plot_heights_compare
        rec, name = self.recording, self.meta["name"]
        axes = []
        for ev, what in ((self.pretrigger, "pre-trigger heights"), (self.triggers, "filtered heights")):
            ax = plot_heights(ev, rec, bins=bins)
            ax.set_title(f"{name}: {what}, {len(ev)} segments")
            axes.append(ax)
            plt.show()
        ax = plot_heights_compare([self.pretrigger, self.triggers], [rec, rec],
                                  labels=["pre-trigger (raw)", "optimum filter"], bins=bins,
                                  colors=["0.4", "tab:red"])
        ax[0].set_title(f"{name}: raw vs filtered heights")
        plt.show()
        return axes + [ax]


def load_results(path: Union[str, Path]) -> StoredResults:
    """The file written by save_results, back as SegmentEvents (+ metadata and the filter)."""
    path = Path(path).with_suffix(".h5")
    with h5py.File(path, "r") as f:
        a = f["metadata"].attrs
        meta = dict(name=str(a["name"]), rate=float(a["rate"]), scale=float(a["scale"]),
                    offset_v=float(a["offset_v"]), dtype=str(a["dtype"]), segments=[int(s) for s in a["segments"]],
                    n_samples=[int(n) for n in a["n_samples"]], path2file=json.loads(a["path2file"]),
                    file_offset=[int(o) for o in a["file_offset"]], created=str(a["created"]),
                    **json.loads(a["user"]))
        p, q, g = f["pretrigger"], f["filtered"], f["filter"]
        P = {k: p[k][()] for k in ("events", "sigma", "filter_height", "mirror", "chunks")}
        Q = {k: q[k][()] for k in ("events", "sigma", "mirror")}
        fi = {k: g[k][()] for k in ("template", "noise_psd", "H", "segment_sigma")}
        fi.update({k: (v.item() if hasattr(v, "item") else v) for k, v in g.attrs.items()})
        params = json.loads(p.attrs["params"])
    segs, rate, vpc = meta["segments"], meta["rate"], meta["scale"]
    k_of = {"k": fi["k"]}
    pre = _events(P["events"], P["sigma"], P["mirror"], P["chunks"], segs, rate, params)
    trig = _events(Q["events"], Q["sigma"], Q["mirror"], np.zeros((0, 4)), segs, rate, k_of)
    of_tab = P["events"].copy()
    of_tab[:, 5] = P["filter_height"]
    seg_sigma = dict(zip(segs, fi["segment_sigma"] / vpc))                   # res.events(): sigma of the filter
    of_sig = np.array([seg_sigma[int(s)] for s in of_tab[:, 0]])
    ev_of = _events(of_tab, of_sig, Q["mirror"], P["chunks"], segs, rate, {**params, **k_of})
    print(f"[results] loaded {path.name} ({meta['created']}): {pre.n_events} pre-trigger events, "
          f"{trig.n_events} filter triggers, {len(segs)} segments")
    return StoredResults(path, meta, pre, ev_of, trig, fi)
