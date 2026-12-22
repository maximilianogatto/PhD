"""
Continuous recording to disk, for runs of hours or weeks.

Separated from the instrument because it is a different job: the submodules
control hardware, this manages files. Its counterpart is postprocess.py, which
reads back exactly what SegmentWriter writes - keeping the two next to each
other is the point.

ON-DISK LAYOUT

    run.json          daq.describe() at the start of the run
    manifest.jsonl    one JSON object per line:
                        the first line records the run (channels, rates)
                        one line per closed FILE
                        one line per GAP, where an error interrupted the run
                        one FROZEN line per gap: the count the old 1 pps
                        counter froze at, paired with the gap's stop_wall
                        one RESUME line at the first chunk after each gap
    edges.i64         1 pps positions, int64, as global SCAN indices
    markers.i64       event positions, int64, same units - written only when
                      marker.terminal is set, so a run without markers simply
                      has no such file
    seg_00000_ai0_20260811T101500Z.f32     signal, float32

ONE FILE PER CHANNEL PER SEGMENT. The alternative - interleaving the channels
scan by scan into one file - costs one write per chunk instead of N, which is
nothing next to the USB transfer, and makes reading a single channel require
striding the whole file. A week of ai0 should be readable without touching ai3.

SCAN INDICES, NOT SAMPLE INDICES. Every position written here counts sample
CLOCK ticks, which advance once per scan of all channels. So the edge table is
shared by every channel and lives in one file, and start_sample in the manifest
means the same thing regardless of how many channels are enabled.

THE 1 PPS IS NOT STORED. Its edges are extracted while streaming and only the
scan indices kept: 0.7 MB/day instead of 8.6 GB/day for the raw channel. Each
edge is an exact atomic second, so the edge table IS the time axis (see
postprocess.times_from_edges). No sample rate is assumed anywhere, which is
what absorbs the oscillator drift - uncorrected it is about 4 s/day.

GAPS ARE RECORDED, NEVER SPLICED. On a DAQmx error the run restarts and writes
a gap line to the manifest, and the next segment starts a new file. Two
segments either side of a gap are NOT contiguous in time, and nothing in the
data itself would tell you - only the manifest does.
"""

import json
import threading
import time
from pathlib import Path

import numpy as np

from _constants import (DATATYPES, DTYPE_OF, INDEX_DTYPE,   # noqa: E402
                        SUFFIX_OF)


class SegmentWriter:
    """Rotating per-channel .f32 files, plus the manifest and edge table.

    Owns every file the run writes. long_run() below does the acquisition and
    hands chunks over; all bookkeeping - which segment, which byte, what to
    log - lives here.
    """

    def __init__(self, outdir, channels, rate, rotate_scans=None,
                 convert_q=None, verbose=True, datatype="float32"):
        self.outdir = Path(outdir)
        self.channels = list(channels)
        self.rate = rate
        self.rotate_scans = rotate_scans     # None = one file per channel
        self.convert_q = convert_q
        self.verbose = verbose

        self.index = -1              # incremented by every rotate()
        self.files = {}              # {channel: open handle}
        self.names = {}              # {channel: filename}
        self.start_scan = 0          # global scan index this segment began at
        self.n = 0                   # scans written to the current segment
        # What the acquisition hands over, and therefore what goes on disk.
        # The suffix is the ONLY thing that distinguishes a 4-byte float file
        # from a 4-byte int one, so it is not cosmetic - and the manifest
        # records it too, because a suffix can be renamed.
        self.datatype = datatype
        try:
            self.dtype = DTYPE_OF[datatype]
            self.suffix = SUFFIX_OF[datatype]
        except KeyError:
            raise ValueError(
                f"datatype {datatype!r} not supported - one of "
                f"{list(DATATYPES)}") from None

        # A second run in the same directory would append to the manifest
        # while restarting BOTH the segment index and the scan numbering at 0.
        # The result reads back silently wrong: load_segment(dir, 0) finds the
        # first run's entry, start_sample values collide, and edges.i64 becomes
        # two runs' atomic seconds concatenated into one table. Refuse instead:
        # a new directory per run costs nothing, and there is no merge of two
        # recordings that would be correct.
        manifest_path = self.outdir / "manifest.jsonl"
        if manifest_path.exists():
            raise FileExistsError(
                f"{manifest_path} already exists - {self.outdir} holds a "
                f"previous run. Appending would restart segment indices and "
                f"scan numbering at 0 on top of the old ones, so the manifest "
                f"and edges.i64 would silently describe two runs at once. Use "
                f"a new directory.")

        self._manifest = open(manifest_path, "x")
        self._edges = open(self.outdir / "edges.i64", "xb")
        self._marks = None          # opened lazily: no markers, no file
        self.rotate(0)               # open the first segment

    # ---------------------------------------------------------------- log
    def log(self, record):
        """Append one line to the manifest and flush it.

        Flushed every time on purpose: the manifest is what makes the data
        interpretable, and a run that dies must leave a usable one behind.
        """
        self._manifest.write(json.dumps(record) + "\n")
        self._manifest.flush()

    # ------------------------------------------------------------ rotation
    def _close_segment(self):
        """Close the open files and record them. Safe before the first one."""
        if not self.files:
            return

        if self.n == 0:
            # An EMPTY segment, and it is not hypothetical: write() rotates as
            # soon as a segment is full, so a run whose length is a whole
            # number of rotations - hours=3 with rotate_minutes=60 - fills
            # segment 2, rotates, opens segment 3, and then stops. Leaving it
            # gives a 0-byte file and a manifest entry claiming a segment that
            # contains nothing, which is exactly the sort of thing that makes
            # someone count their files and doubt the whole recording.
            for channel in self.channels:
                self.files[channel].close()
                (self.outdir / self.names[channel]).unlink(missing_ok=True)
            self.files.clear()
            self.index -= 1          # rotate() will re-use this number
            return

        closed_wall = time.time()
        for channel in self.channels:
            f = self.files[channel]
            if f.closed:         # closed and logged by an earlier, failed call
                continue
            # write() goes channel by channel, so an interrupt between two
            # leaves one file a chunk longer than n; cut it back to what the
            # manifest line is about to say. Only then: on Windows truncating
            # a file someone has memory-mapped fails, even to the same size.
            if f.tell() != self.n * self.dtype.itemsize:
                f.truncate(self.n * self.dtype.itemsize)
            f.close()
            name = self.names[channel]
            self.log({"file": name, "channel": channel, "index": self.index,
                      "start_sample": self.start_scan, "n": self.n,
                      "nominal_rate": self.rate, "closed_wall": closed_wall})
            if self.convert_q is not None:
                self.convert_q.put((self.outdir / name, self.start_scan,
                                    self.rate, channel))
        if self.verbose:
            mb = self.n * 4 * len(self.channels) / 1e6
            print(f"  [{self.index:05d}] {self.n:,} scans x "
                  f"{len(self.channels)} ch  {mb:,.0f} MB")
        self.files.clear()

    def rotate(self, scan):
        """Close the current segment and open the next one at `scan`.

        WHAT ROTATION IS. Every `rotate_minutes` the writer closes the file it
        is filling and starts a new one. The data is unbroken across the join
        - scan indices are global and continuous, and load_segment plus the
        manifest reassemble it exactly - so rotation changes nothing about the
        recording. It is purely about what you can DO with the bytes while the
        run continues.

        WHY BOTHER, when one file per channel is simpler (and is the default):

        1. A CLOSED FILE CAN BE TOUCHED. Compressed, converted to HDF5, copied
           to the group server, backed up by rsync. An open file that is still
           being appended to cannot be safely copied - you get a torn read -
           and cannot be compressed at all. On a week-long run this is the
           difference between archiving as you go and waiting a week.

        2. BLAST RADIUS. A filesystem error, a full disk, a bad sector costs
           you the segment being written, not the whole run. With one 60 GB
           file it costs everything after the damage.

        3. TOOLS. A 60 GB file is awkward: some filesystems and a lot of
           utilities are unhappy with it, and anything that wants to read it
           whole needs 60 GB of RAM. Hourly files are 360 MB and ordinary.

        WHY IT IS NOT THE DEFAULT. For a run of minutes or hours none of the
        above applies, and four files in a directory is easier to understand
        than fifty. rotate_minutes=None means never rotate.

        The index increments on EVERY rotation, unconditionally. (v1 only
        incremented it when HDF5 conversion was enabled, so with the default
        settings every manifest entry claimed to be segment 0 and
        load_segment() could only ever find the first.)
        """
        self._close_segment()
        self.index += 1
        stamp = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
        for channel in self.channels:
            name = f"seg_{self.index:05d}_{channel}_{stamp}{self.suffix}"
            self.names[channel] = name
            self.files[channel] = open(self.outdir / name, "wb")
        self.start_scan = scan
        self.n = 0

    # ------------------------------------------------------------- writing
    def write(self, data, scan):
        """Write one chunk - {channel: array} - and rotate if the segment is
        full. `scan` is the global index of the chunk's first sample.

        Flushed per chunk (about 5 per second) so the tail of a file can be
        read while it is still being written.
        """
        length = 0
        for channel in self.channels:
            values = data[channel]
            values.astype(self.dtype, copy=False).tofile(self.files[channel])
            self.files[channel].flush()
            length = len(values)
        self.n += length

        if self.rotate_scans is not None and self.n >= self.rotate_scans:
            self.rotate(scan + length)
        return length

    def write_edges(self, edges):
        """Append 1 pps positions. Shared by every channel: they are scan
        indices, and all channels are on the same scan clock."""
        if len(edges):
            edges.astype(INDEX_DTYPE, copy=False).tofile(self._edges)
            self._edges.flush() # flush so the tail of the file can be read while it is still being written

    def resume(self, scan, chunk_scans):
        """Log the first chunk after a gap. Records how many edges and marks
        were written before it, because the counters were restarted with the
        AI task and only entries after that point share the new scan clock."""
        self.log({"event": "resume", "sample": scan, "wall": time.time(),
                  "chunk_scans": chunk_scans,
                  "edge_index": self._edges.tell() // INDEX_DTYPE.itemsize,
                  "mark_index": (0 if self._marks is None else
                                 self._marks.tell() // INDEX_DTYPE.itemsize)})

    def write_marks(self, marks):
        """Append marker scan indices. Opened on first use, so a run with no
        marker line simply has no markers.i64 rather than an empty one."""
        if not len(marks):
            return
        if self._marks is None:
            self._marks = open(self.outdir / "markers.i64", "xb")
        marks.astype(INDEX_DTYPE, copy=False).tofile(self._marks)
        self._marks.flush()

    def close(self):
        """Close the final segment and every file this writer owns."""
        self._close_segment()
        if self.convert_q is not None:
            self.convert_q.put(None)      # exactly once, at the very end
        self._edges.close()
        if self._marks is not None:
            self._marks.close()
        self._manifest.close()


class LongRun:
    """Handle for a long_run() started with background=True.
    
    This class is a object to manipulate a long_run() thread. It is returned by long_run() when background=True, and can be used to check the status of the run, stop it, or wait for it to finish.
    """

    def __init__(self, daq, target, outdir):
        self._daq, self.outdir = daq, Path(outdir)
        self.error = None            # the exception that ended the run, if any
        self._thread = threading.Thread(target=self._run, args=(target,),
                                        daemon=True, name="long_run")
        self._thread.start()

    def _run(self, target):
        try:
            target()
        except BaseException as e:
            self.error = e           # otherwise only printed by the thread
            raise

    @property
    def alive(self):
        return self._thread.is_alive()

    def status(self):
        """Live progress: scans, seconds, current segment, and the error
        that ended the run if one did."""
        return dict(self._daq._run_state, alive=self.alive,
                    outdir=str(self.outdir),
                    error=None if self.error is None else repr(self.error))

    def stop(self, timeout=60):
        """Ask the run to finish; the current segment is closed cleanly.
        Re-raises the error that ended the run, if one did."""
        self._daq._stop.set()
        return self.join(timeout)

    def join(self, timeout=None):
        """Wait for the run. Re-raises the error that ended it, if one did."""
        self._thread.join(timeout)
        if self.error is not None:
            raise self.error
        return not self.alive

    def __repr__(self):
        state = "running" if self.alive else "finished"
        return f"<LongRun {state} {self.outdir}>"
