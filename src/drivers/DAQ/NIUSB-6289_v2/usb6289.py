"""
QCoDeS driver for the NI USB-6289 - v2, split into instrument submodules.

STATUS. Everything from v1 is ported: analog in, analog out, the 1 pps
counter, long_run() and wiring(). Added since: a second counter that
timestamps external markers. Exercised on the real board: DC levels, waveform generation,
clock_check against the FS725 rubidium, and a 300 s triggered acquisition
with the 1 pps, the AI trigger and the AO trigger all on PFI8.

The organisation of the whole driver - what each class is and why - is
documented on the USB6289 class below. The short version: the v1 driver
spelled the subsystem tree with an underscore convention (ai_rate, ao_freq,
pps_terminal), and submodules make it structural. Parameter full_names are
unchanged - daq.ai.rate is still `daq_ai_rate` - so existing databases keep
working.

Not importable as a package: the directory name has a hyphen. Same bootstrap
as v1:

    import sys; sys.path.insert(0, ".../NIUSB-6289_v2")
    from usb6289 import USB6289

    daq = USB6289("daq", device="Dev1")
    daq.ai.enable("ai0", "ai3")
    daq.ai.rate(25_000)
    daq.ai.duration(10)
    data = daq.ai.acquire()           # {'ai0': ..., 'ai3': ...}
"""

import json
import queue
import sys
import textwrap
import threading
import time
from collections import deque
from pathlib import Path

import numpy as np
import nidaqmx
from qcodes.instrument import Instrument

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

from _ai import AnalogInput      # noqa: E402  (after the path bootstrap)
from _pps import PPSCounter      # noqa: E402
from _ao import AnalogOutput     # noqa: E402
from _marker import MarkerCounter               # noqa: E402
from _longrun import LongRun, SegmentWriter    # noqa: E402
from postprocess import _hdf5_worker           # noqa: E402

try:
    from pinout_6289 import nearest_ground, pin_of, signal_at, table
except ImportError:                            # the driver still works
    pin_of = nearest_ground = signal_at = table = None

# Fallbacks only - the real numbers come from the device. Measured on a
# USB-6289: single 666,666.67 S/s (20 MHz / 30), multi-channel 500,000 S/s
# AGGREGATE. The two limits are different, so both are queried.
from _constants import (AI_CHANNELS, AI_MAX_MULTI_FALLBACK,   # noqa: E402
                        AI_MAX_SINGLE_FALLBACK, AI_RANGES,
                        AO_CHANNELS, COUNTERS, M_SERIES_DEFAULTS,
                        DTYPE_OF, PFI_LINES)

# DEFAULT counter terminals, from the M Series user manual. NOT a restriction:
# every PFI line on an M Series board is fully routable to every timing signal,
# which is exactly what distinguishes it from the older E Series, where PFI 0
# really was the AI start trigger and nothing else. These are only the pins a
# counter uses when you do not say otherwise - worth knowing because a counter
# left on its defaults will quietly grab them.
#
# terminal_roles() prefers what the DEVICE reports and falls back to this.


class USB6289(Instrument):
    """The NI USB-6289, as a tree of QCoDeS submodules.

    ================================================================= THE TREE

        USB6289                       Instrument
        |-- device, caps              the DAQmx handle + what the board reports
        |-- _counter_owners           arbitration for the 2 counters
        |
        |-- ai                        InstrumentModule     <- the AI task
        |   |-- rate, duration, trigger, conv_rate, actual_rate, n_samples
        |   |-- time_axis, atom_time_axis          (custom Parameter classes)
        |   |-- ai0 ... ai31          InstrumentChannel x32
        |   |   `-- enabled, v_min, v_max, terminal_config, time_offset, trace
        |   `-- channels              ChannelList - the same 32, as a group
        |
        |-- pps                       InstrumentModule     <- the 1 pps counter
        |   `-- terminal, counter, running, n_edges, measured_rate, ppm
        |                             (no channels: one counter, one job)
        |
        |-- marker                    InstrumentModule     <- the event counter
        |   `-- terminal, counter, running, n_marks, enabled
        |                             (no channels either; ScanStamper is the
        |                              mechanism both counters share)
        |
        `-- ao                        InstrumentModule     <- the AO task
            |-- shape, freq, amp, offset, rate, duty, trigger, wave_channel
            |-- actual_freq, running, dc_levels, fifo_samples, buffer_len
            |-- ao0 ... ao3           InstrumentChannel x4
            |   `-- role, dc
            `-- channels              ChannelList - the same 4, as a group

    36 channel objects, 4 modules, 1 instrument.

    =============================================== WHAT EACH LEVEL MAY OWN

    USB6289 - Instrument. The physical board. The only object you construct,
    the only one with a name in QCoDeS's global registry, and the only one
    with a close(). It owns three kinds of thing:

      * what belongs to the BOARD: device, caps (queried once, before any
        submodule, because their validators are built from it), and the
        counter claims;
      * anything needing TWO SUBSYSTEMS AT ONCE: acquire_with_pps (the
        counters must start before the AI clock), clock_check (ai + pps +
        optionally ao), long_run (ai + pps + marker);
      * lifecycle. close() has to tear down ao, pps and marker by hand,
        because submodules have no close hook of their own.

    ai / pps / marker / ao - InstrumentModule. One of each. A module is a
    SUBSYSTEM: a task, a clock, a trigger. It owns every setting the hardware
    decides once for the whole task - you cannot give two AI pins different
    sample rates, so `rate` lives here and not on the channel. `pps` and
    `marker` show that a module is not about size or repetition: neither has
    any channels, because each is one counter doing one job.

    Those two are the same mechanism (ScanStamper, in _stamper.py) pointed at
    different wires: a counter that records the scan index of every pulse on a
    PFI line. The rubidium gives atomic seconds - the RULER - and whatever the
    OPX sends gives events. The board has exactly two counters and both are
    spoken for; a start trigger needs none, because it is not timestamped, it
    DEFINES scan 0.

    AIChannel / AOChannel - InstrumentChannel. 32 and 4 identical copies. A
    channel owns only what the HARDWARE lets each pin decide for itself: an AI
    pin has its own programmable gain (v_min/v_max) and terminal
    configuration; an AO pin has a role and a level. Nothing about time lives
    here. They must be InstrumentChannel rather than InstrumentModule for one
    mechanical reason: ChannelList type-checks its members against it.

    channels - ChannelList. Not new objects: daq.ai.ai0 and daq.ai.channels[0]
    are the same instance, reachable two ways. The list exists for broadcast -
    daq.ao.channels.dc() returns all four levels in one call.

    The ai/ao asymmetry is the hardware's, not a design choice: an AI pin is
    either in the task or not (`enabled`), while an AO pin has three states
    (`role`), because the board can drive it either from the clocked buffer or
    from an untimed write.

    ========================================= THE RULE THAT DECIDES PLACEMENT

    Every placement above answers one question - WHO DOES THE HARDWARE LET
    DECIDE THIS?

        decided per pin ................ the CHANNEL   v_max, role, dc
        decided once per task/clock .... the MODULE    rate, duration, freq
        decided for the whole board,
          or needs two subsystems ...... the ROOT      caps, clock_check
        no hardware involved at all .... NOT IN THE TREE

    ================================================= FILES ARE NOT CLASSES

        usb6289.py      USB6289(Instrument)                    in the tree
        _ai.py          AnalogInput, AIChannel, 3 Parameters   in the tree
        _stamper.py     ScanStamper - the counter mechanism    in the tree
        _pps.py         PPSCounter(ScanStamper)                in the tree
        _marker.py      MarkerCounter(ScanStamper)             in the tree
        _ao.py          AnalogOutput, AOChannel                in the tree
        _longrun.py     SegmentWriter, LongRun                 NOT in the tree
        postprocess.py  free functions                         NOT in the tree
        livescope.py    RunFiles, LiveScope                    NOT in the tree
        pinout_6289.py  the screw-terminal table               NOT in the tree

    The last four import numpy and nothing else - no qcodes, no nidaqmx. That
    is the point of the last row of the placement rule: SegmentWriter manages
    files, and a .f32 file is not a property of the hardware. It has no
    parameters, no snapshot and no parent, so it is a plain class. The payoff
    is that a week-long recording can be analysed on a laptop that has never
    had NI-DAQmx installed. long_run() itself stays a method here, because it
    drives hardware; it just hands all the bookkeeping to SegmentWriter.

    ======================================= WHY NOT THREE SEPARATE INSTRUMENTS

    ai, pps and ao could each have been an Instrument. They are not, because
    they share one board and one 20 MHz timebase - and this driver depends on
    that. The counter counts the AI subsystem's own sample clock, and the
    whole point of clock_check is that the AO and AI clocks are wrong
    TOGETHER, so the board cannot detect its own error. Three registry entries
    with no parent would express none of that, the snapshot would not nest,
    and close() on one would not touch the others.
    """

    def __init__(self, name, device="Dev1", **kwargs):
        super().__init__(name, **kwargs)
        self.device = device

        # Before any submodule: their validators are built from this.
        self.caps = self._read_capabilities()

        # Which counter is in use, and by whom. The board has two; nothing
        # else arbitrates them, so a second counter user would silently
        # collide with the 1 pps. See claim_counter().
        self._counter_owners = {}

        # --- long_run state, read from other threads while a run is going
        self._stop = threading.Event()
        self._run_state = {}
        self._live = deque()         # (index, value) blocks, see _append_live
        self._live_rate = None       # scans/s, set when a run starts

        self.add_submodule("ai", AnalogInput(self))
        self.add_submodule("pps", PPSCounter(self))
        self.add_submodule("ao", AnalogOutput(self))
        self.add_submodule("marker", MarkerCounter(self))

        self.connect_message()

    # ==================================================== capabilities
    def _read_capabilities(self):
        """What this board actually has. Falls back to the data sheet when the
        device is unreachable, so the module still imports."""
        try:
            dev = nidaqmx.system.Device(self.device)
            ai = tuple(c.name.split("/")[-1] for c in dev.ai_physical_chans)
            ao = tuple(c.name.split("/")[-1] for c in dev.ao_physical_chans)
            # ci_ not co_: counter INPUTS. co_physical_chans also lists
            # freqout, which cannot count edges.
            ctr = tuple(c.name.split("/")[-1] for c in dev.ci_physical_chans)
            terminals = tuple(dev.terminals)
            ai_max_rate = float(dev.ai_max_single_chan_rate)
            ai_max_multi_rate = float(dev.ai_max_multi_chan_rate)
            ao_max_rate = float(dev.ao_max_rate)
            ranges = tuple(sorted({abs(v) for v in dev.ai_voltage_rngs if v}))
        except Exception:
            ai, ao, ctr = AI_CHANNELS, AO_CHANNELS, COUNTERS
            terminals = tuple(f"/{self.device}/{p}" for p in PFI_LINES)
            ai_max_rate = AI_MAX_SINGLE_FALLBACK
            ai_max_multi_rate = AI_MAX_MULTI_FALLBACK
            ao_max_rate = 1_000_000.0
            ranges = AI_RANGES
        return {"ai": ai, "ao": ao, "ctrs": ctr, "terminals": terminals,
                "ai_max_rate": ai_max_rate,
                "ai_max_multi_rate": ai_max_multi_rate,
                "ao_max_rate": ao_max_rate, "ranges": ranges}

    # ================================================ counter arbitration
    def claim_counter(self, counter, owner):
        """Reserve one of the board's counters.

        There are two, and DAQmx would fail with a resource error deep inside
        a run if two subsystems took the same one. This turns that into a
        readable error before any hardware is touched. It is deliberately the
        root's job: the counters belong to the board, not to whoever happens
        to be using one today.
        """
        held_by = self._counter_owners.get(counter)
        if held_by is not None and held_by != owner:
            free = [c for c in self.caps["ctrs"]
                    if c not in self._counter_owners]
            raise RuntimeError(
                f"counter {counter} is already in use by {held_by}. This "
                f"board has {list(self.caps['ctrs'])}; "
                f"{'free: ' + str(free) if free else 'none are free'}.")
        self._counter_owners[counter] = owner
        return counter

    def release_counter(self, counter):
        self._counter_owners.pop(counter, None)

    # ============================================= cross-subsystem measures
    def acquire_with_pps(self):
        """One record on every enabled AI channel, plus the atomic seconds
        that fell inside it.

        Returns ({channel: array}, edges). `edges` are scan indices, so an
        event at scan k and an atomic second at scan e are on the same ruler -
        no clock conversion, no assumption about the rate.

        Scan 0 is whatever ai.trigger points at. Point it at pps.terminal and
        scan 0 IS an atomic second (the first edge comes back as 0); point it
        at the QM marker and the first edge tells you how far the next atomic
        second was from the start of the shot.

        SO SCAN 0 IS THE TRIGGER, ALWAYS, and that is where the atomic time
        axis puts t = 0 - not on the first edge, which on an ordinary
        triggered run is 0.8 s into the record and carries no meaning beyond
        the phase between two unrelated clocks. The rubidium sets the SCALE of
        that axis; the trigger sets its ZERO. See postprocess.times_from_edges
        if you need the other convention (origin="edge").

        MARKERS TOO, if marker.terminal is set. A one-shot acquisition gets
        them exactly as long_run does - the counter runs alongside the record -
        and they come back on daq.marker.last_marks rather than in the return
        value, so this call keeps its two-item signature:

            data, edges = daq.acquire_with_pps()
            marks = daq.marker.last_marks          # scan indices, or None
            t = times_from_edges(marks, edges,
                                 scans_per_second=daq.ai.actual_rate())

        Lives on the instrument, not on any submodule, because it drives all
        of them: the counters have to be started before the AI clock runs, and
        stopped and joined before their queues are drained.
        """
        use_marker = bool(self.marker.terminal())

        # Both counters BEFORE the AI task - they count ai/SampleClock, so
        # they have to be watching before that clock runs.
        if use_marker:
            self.marker.start()
        self.pps.start()
        try:
            data = self.ai.acquire()
        finally:
            # Collect inside the finally, not after it: stop() joins the
            # reader, so the queue is complete either way, and on a failed
            # acquisition whatever WAS caught still says when the failure
            # happened. Draining also leaves nothing behind.
            self.pps.stop()
            self.pps.set_last_edges(self.pps.collect())
            if use_marker:
                self.marker.stop()
                self.marker.set_last_marks(self.marker.collect())
        return data, self.pps.last_edges

    def clock_check(self, seconds=None, verbose=True):
        """Measure the board's clock against the rubidium 1 pps.

        The counter counts ai/SampleClock - scans - and the 1 pps is its
        sample clock, so each value it returns is "how many scans had been
        taken when this atomic second arrived". The differences between those
        values ARE the true sample rate, in scans per atomic second.

        Returns a dict; also prints a table unless verbose=False.

        If a channel has role 'wave', the waveform is generated during the
        measurement and looked at in the data, giving a second reading of the
        same numbers. It can only ever CONFIRM, never detect: the DAC and the
        ADC divide the same 20 MHz timebase, so the square always measures
        exactly ai.rate/ao.freq samples per period however wrong the clock is -
        they are wrong together. The board cannot see its own error. Only the
        rubidium can.

        Wiring:
            1 pps -> pps.terminal, e.g. /Dev1/PFI9 (terminal 83, D GND 82)
            AO 0  -> AI 0          (terminal 15 -> 1, grounds 16 -> 3)

        Point ai.trigger AND ao.trigger at pps.terminal as well and both start
        on the same atomic second, so the square begins in a known phase.
        """
        previous = self.ai.duration()
        if seconds is not None:
            self.ai.duration(seconds)
        # Capture it NOW: the finally below puts the old duration back, so
        # reading it afterwards would describe the wrong acquisition. (v1 read
        # it afterwards, so clock_check(seconds=5) called with a 0.1 s
        # duration reported "expected ~0 edges" and never warned about a
        # counter that was catching none.)
        measured_for = self.ai.duration()
        try:
            if self.ao.wave_channel():
                with self.ao.generating():      # runs during the read
                    data, counts = self.acquire_with_pps()
            else:
                data, counts = self.acquire_with_pps()
        finally:
            self.ai.duration(previous)

        nominal = self.ai.actual_rate()
        expected = int(measured_for)
        raw = self.pps.last_edges_raw
        result = {"counts": counts, "n_edges": len(counts),
                  "n_edges_expected": expected, "nominal_rate": nominal,
                  "true_rate": self.pps.measured_rate(),
                  "ppm": self.pps.ppm(),
                  "n_dropped": (0 if raw is None else len(raw) - len(counts))}

        if len(counts) < expected - 1:
            self.log.warning(
                "caught %d of ~%d expected 1 pps edges - the reader may not "
                "be keeping up, or the pulse is not reaching %s",
                len(counts), expected, self.pps.terminal())

        # Square-wave cross-check: rising crossings of the mid level, on
        # whichever AI channel the loopback is wired to (the first enabled).
        result["square_channel"] = None
        result["samples_per_period"] = None
        result["true_freq"] = None
        if self.ao.wave_channel() and data:
            name = next(iter(data))
            trace = data[name]
            if trace.max() - trace.min() > 0.5:
                mid = (trace.max() + trace.min()) / 2
                hi = trace >= mid
                crossings = np.flatnonzero(~hi[:-1] & hi[1:]) + 1
                if len(crossings) >= 2:
                    result["square_channel"] = name
                    result["n_periods"] = len(crossings)
                    result["samples_per_period"] = float(
                        np.diff(crossings).mean())
                    if result["true_rate"] and np.isfinite(result["true_rate"]):
                        result["true_freq"] = (self.ao.freq()
                                               * result["true_rate"] / nominal)

        if verbose:
            self._print_clock_check(result)
        return result

    @staticmethod
    def _print_clock_check(r):
        counts = r["counts"]
        print(f"1 pps edges caught: {r['n_edges']} "
              f"(expected ~{r.get('n_edges_expected', '?')})")
        if r.get("n_dropped"):
            print(f"  {r['n_dropped']} latched value(s) discarded - not whole "
                  f"atomic seconds (normally the end-of-acquisition one)")
        if r["n_edges"] < 2:
            print("  too few - is the 1 pps on pps.terminal, and did the "
                  "acquisition run long enough to span a second?")
            return
        print("\n  edge   scan index   scans since previous")
        for i, c in enumerate(counts[:12]):
            step = "" if i == 0 else f"{counts[i] - counts[i - 1]:,}"
            print(f"  {i:4d}   {int(c):10,}   {step:>10}")
        if len(counts) > 12:
            print(f"   ... {len(counts) - 12} more")

        print(f"\n  nominal rate           {r['nominal_rate']:12,.3f} S/s")
        print(f"  true rate vs rubidium  {r['true_rate']:12,.3f} "
              f"scans/atomic second")
        print(f"  board clock error      {r['ppm']:+12.1f} ppm "
              f"({'fast' if r['ppm'] < 0 else 'slow'})")

        if r.get("samples_per_period"):
            print(f"\n  square on {r['square_channel']}: {r['n_periods']} "
                  f"periods, {r['samples_per_period']:.3f} samples each")
            if r["true_freq"]:
                print(f"  its real frequency is {r['true_freq']:.4f} Hz")

        print(f"\n  over a day that error is "
              f"{abs(r['ppm']) * 86400 / 1e6:.2f} s")

    def reset(self, zero=True):
        """A clean slate between experiments, without reconstructing anything.

        Resets what ACCUMULATES - output roles and levels, enabled inputs, the
        trigger, the on_armed callback - and stops both counters. Returns
        nothing; call setup() afterwards as if the instrument were new.

        What it deliberately does NOT touch: pps.terminal and marker.terminal,
        because those describe the WIRING rather than the configuration. The
        cable is still where it was, and clearing them would only mean typing
        them in again after every reset.
        """
        for name in ("pps", "marker"):
            module = getattr(self, name, None)
            if module is not None:
                try:
                    module.stop()
                except Exception:
                    pass
        self.ao.reset(zero=zero)
        self.ai.reset()

    # ================================================================= check
    def check(self, verbose=True, strict=False):
        """Validate the whole configuration WITHOUT acquiring or generating.

        Put it at the top of a script. The alternative is finding out hours
        in, when start() or long_run() finally builds the task and DAQmx
        objects to something you set before lunch.

        It exists because the interesting constraints span parameters -
        amp + |offset| against the output range, rate x channels against the
        aggregate limit, a trigger terminal that must actually be routable -
        and a `vals=` validator sees one parameter at a time. Checking those
        at set time would also make legal transitions impossible: going from
        (amp 1, offset 0) to (amp 8, offset 4) passes through an invalid state
        whichever order you assign them in.

        Returns a list of (level, where, message), empty if all is well.
        level is 'error' (this configuration cannot run) or 'warning' (it can
        run, but probably not the way you intended). strict=True raises on any
        error instead of returning.

            daq.check()                 # prints a report
            if daq.check(verbose=False):
                ...                     # something to say
            daq.check(strict=True)      # refuse to continue
        """
        problems = []
        for name in ("ai", "pps", "ao", "marker"):
            module = getattr(self, name, None)
            if module is not None and hasattr(module, "check"):
                problems.extend(module.check())

        # --- cross-subsystem: only the root can see these
        if self.ai.trigger() and self.ao.wave_channel() \
                and not self.ao.trigger():
            problems.append((
                "warning", "daq",
                f"ai.trigger is {self.ai.trigger()} but ao.trigger is None, "
                f"so the waveform free-runs and its phase at scan 0 is "
                f"arbitrary. Point both at the same terminal to fix the phase."))

        if self.pps.terminal() and self.ai.trigger() == self.pps.terminal():
            problems.append((
                "warning", "daq",
                "ai.trigger and pps.terminal are the same line, so scan 0 IS "
                "an atomic second and the first edge comes back as 0. "
                "Deliberate and useful - flagged only so it is not a "
                "surprise."))

        if verbose:
            self._print_check(problems)
        if strict:
            errors = [p for p in problems if p[0] == "error"]
            if errors:
                raise RuntimeError(
                    "configuration cannot run:\n" +
                    "\n".join(f"  [{where}] {message}"
                              for _, where, message in errors))
        return problems

    def _print_check(self, problems):
        if not problems:
            print(f"{self.name}: configuration OK")
            return
        errors = sum(1 for level, _, _ in problems if level == "error")
        warnings = sum(1 for level, _, _ in problems if level == "warning")
        notes = len(problems) - errors - warnings
        print(f"{self.name}: {errors} error(s), {warnings} warning(s), "
              f"{notes} note(s)")
        for level, where, message in problems:
            tag = {"error": "ERROR  ",
                   "warning": "warning"}.get(level, "note   ")
            first, *rest = textwrap.wrap(message, 68)
            print(f"  {tag} [{where:3}] {first}")
            for line in rest:
                print(f"{'':16}{line}")      # aligns under the message

    # =============================================================== pinout
    # The screw-terminal table is static - it is the connector, not the
    # configuration - so it lives in pinout_6289.py as plain data. These are
    # thin wrappers, here only because "which terminal is ai3?" is the most
    # asked question in the lab and `daq.` is where people look for it.
    # For the LIVE configuration - what to plug in for what is set up right
    # now - use wiring() below instead.

    @staticmethod
    def pin_of(signal):
        """Screw terminal carrying a signal: daq.pin_of('ai3') -> 10.

        Accepts 'ai3', 'AI 3', 'Dev1/ai3', 'PFI8', 'AI GND'. Grounds appear on
        many pins, so those return a list - use nearest_ground() to pick one.
        """
        if pin_of is None:
            raise RuntimeError("pinout_6289.py is not importable")
        return pin_of(signal)

    @staticmethod
    def signal_at(pin):
        """The inverse: daq.signal_at(10) -> 'AI 3'. What IS this terminal?"""
        if signal_at is None:
            raise RuntimeError("pinout_6289.py is not importable")
        return signal_at(pin)

    @staticmethod
    def nearest_ground(pin, ground="AI GND"):
        """The ground pin closest to `pin` - the one to actually wire to.

        ground is 'AI GND', 'AO GND' or 'D GND'. Which one matters: returning
        a signal through the wrong ground is how you get a mains hum you
        cannot explain.
        """
        if nearest_ground is None:
            raise RuntimeError("pinout_6289.py is not importable")
        return nearest_ground(pin, ground)

    @staticmethod
    def pinout():
        """Print the whole 128-pin connector, both halves side by side."""
        if table is None:
            raise RuntimeError("pinout_6289.py is not importable")
        table()

    def terminals(self, physical=True, verbose=True):
        """Terminals that can be a start trigger or carry the 1 pps.

        The board reports two very different kinds of routable terminal, and
        the difference decides what you can use each one for:

          PHYSICAL - a PFI line with a screw terminal. A cable can be plugged
                     into it, so a signal from OUTSIDE the board can arrive
                     here. The 1 pps needs one of these.
          INTERNAL - a route with no pin at all: /Dev1/ai/SampleClock,
                     /Dev1/Ctr0InternalOutput and friends. One subsystem can
                     trigger another through these, but nothing external can
                     reach them.

        So: ai.trigger and ao.trigger accept EITHER. pps.terminal must be a
        physical one - a pulse from the rubidium cannot arrive on an internal
        route.

        The ground pin is listed too, because a digital input needs a return
        and the board does not make them equally convenient: PFI 8-15 each sit
        NEXT to a D GND pin, while PFI 0-7 are 2 to 9 pins away from the
        nearest one. For an external TTL - a 1 pps, a marker from another
        instrument - prefer a PFI 8-15 line: a short return loop picks up less,
        and adjacent screws are simply easier to get right at the terminal
        block.

        Returns [(terminal, pin, ground_pin)], pin None for internal routes.
        """
        rows = []
        for terminal in self.caps["terminals"]:
            line = terminal.split("/")[-1]
            pin = ground = None
            if pin_of is not None:
                try:
                    found = pin_of(line)
                    pin = found[0] if isinstance(found, list) else found
                    ground = nearest_ground(pin, "D GND")
                except KeyError:
                    pin = ground = None
            if physical and pin is None:
                continue
            rows.append((terminal, pin, ground))

        if verbose:
            kind = "physical (a cable can reach these)" if physical \
                else "every routable terminal"
            print(f"{self.name}: {len(rows)} {kind}")
            for terminal, pin, ground in rows:
                if pin is None:
                    print(f"   {terminal:<28} internal route")
                    continue
                near = "adjacent" if abs(ground - pin) == 1 \
                    else f"{abs(ground - pin)} pins away"
                print(f"   {terminal:<28} terminal {pin:>3}   "
                      f"D GND {ground:>3} ({near})")
            if physical:
                print("\n   ai.trigger / ao.trigger accept these AND internal "
                      "routes - terminals(physical=False) for the rest.")
                print("   pps.terminal must be one of these: the pulse comes "
                      "from outside the board.")
                print("   Prefer a line whose D GND is adjacent for an "
                      "external TTL.")
        return rows

    def terminal_roles(self, verbose=True):
        """Every PFI line: its pins, what YOU are using it for, and what the
        board would use it for by default.

        NO PFI LINE IS DEDICATED. On an M Series board every PFI is routable to
        every timing signal - start trigger, sample clock, counter source or
        gate - so "which pin is the trigger pin?" has no answer beyond "the one
        you chose". (On the older E Series it did: PFI 0 was the AI start
        trigger. That is not this board.)

        What the manual does define is the pin each counter uses WHEN YOU DO
        NOT SAY OTHERWISE. This driver always says otherwise - pps routes the
        counter's sample clock explicitly - so the defaults constrain nothing
        here. They are worth seeing anyway: a counter left on its defaults in
        some other script will quietly take those lines.

        Where possible the defaults are read back FROM THE DEVICE rather than
        from the table, on the same principle as everything else in this
        driver.

        Returns [(line, pin, ground, in_use_by, default_role)].
        """
        in_use = {}
        for label, terminal in (("ai.trigger", self.ai.trigger()),
                                ("ao.trigger", self.ao.trigger()),
                                ("pps.terminal", self.pps.terminal())):
            if terminal:
                in_use.setdefault(terminal.split("/")[-1], []).append(label)

        defaults = dict(M_SERIES_DEFAULTS)
        source = "the M Series manual"
        try:
            queried = {}
            for counter in self.caps["ctrs"]:
                with nidaqmx.Task() as task:
                    channel = task.ci_channels.add_ci_count_edges_chan(
                        f"{self.device}/{counter}")
                    line = channel.ci_count_edges_term.split("/")[-1]
                    queried[line] = f"{counter.upper()} SRC (default)"
            if queried:
                defaults.update(queried)
                source = "the device, with the manual for the rest"
        except Exception:
            pass

        rows = []
        for terminal, pin, ground in self.terminals(physical=True,
                                                    verbose=False):
            line = terminal.split("/")[-1]
            rows.append((line, pin, ground,
                         ", ".join(in_use.get(line, [])) or "",
                         defaults.get(line, "")))

        if verbose:
            print(f"{self.name}: PFI lines - defaults from {source}\n")
            print(f"   {'line':<7}{'pin':>4}{'D GND':>7}   "
                  f"{'in use by':<24}{'default role'}")
            print("   " + "-" * 68)
            for line, pin, ground, using, role in rows:
                near = "" if abs(ground - pin) == 1 else " (far)"
                print(f"   {line:<7}{pin:>4}{ground:>7}{near:<6} "
                      f"{using:<24}{role}")
            free = [r[0] for r in rows if not r[3]]
            print(f"\n   free right now: {free}")
            print("   Any of them can be a trigger or carry the 1 pps - the "
                  "defaults above are\n   not reservations, only what a "
                  "counter takes if nobody tells it otherwise.")
        return rows

    # ================================================================ wiring
    def wiring(self, verbose=True):
        """Every screw terminal to connect, for the CURRENT settings.

        Returns the table as a list of row dicts - role, channel, connection,
        terminal (the screw-terminal NUMBER), signal (its name on the pinout
        sheet) and note - and prints it unless verbose=False. The rows are
        the deliverable: they go straight into a DataFrame, a lab notebook, or
        a JSON file taped to the breakout box.

            rows = daq.wiring()
            pandas.DataFrame(rows)                     # a real table
            json.dump(rows, open("wiring.json", "w"))  # what was plugged in

        It reads the live configuration, so it changes as you enable channels
        or move the waveform - it describes what the driver is about to ask
        the hardware for, not what a data sheet says in general. Every
        connection has a return: on a multiplexed board a floating input does
        not read zero, it reads whatever the mux left behind.
        """
        if pin_of is None:
            if verbose:
                print("pinout_6289.py not importable - cannot resolve terminals")
            return []

        rows, notes = [], []

        def add(role, channel, connection, signal, note="", pin=None):
            if pin is None:
                try:
                    pin = pin_of(signal)
                except KeyError:
                    pin = None
                if isinstance(pin, list):       # grounds live on many pins
                    pin = pin[0]
            rows.append({"role": role, "channel": channel,
                         "connection": connection, "terminal": pin,
                         "signal": signal, "note": note})

        # ------------------------------------------------------ analog input
        try:
            self.ai._check_channel_set(self.ai.active)
        except ValueError as e:
            notes.append(f"INVALID: {e}")

        for channel in self.ai.active:
            n = channel.index
            cfg = channel.terminal_config()
            name = channel.short_name
            signal_pin = pin_of(f"AI {n}")
            add("ai", name, "signal (+)", f"AI {n}",
                f"{channel.v_min():+g}..{channel.v_max():+g} V {cfg}",
                pin=signal_pin)

            if cfg == "DIFF":
                add("ai", name, "signal (-)", f"AI {n + 8}",
                    f"negative half of {name}; ai{n + 8} cannot be used alone")
            elif cfg == "NRSE":
                sense = "AI SENSE" if n < 16 else "AI SENSE 2"
                add("ai", name, "reference", sense)
            else:
                add("ai", name, "return", "AI GND",
                    pin=nearest_ground(signal_pin, "AI GND"))

        # ------------------------------------------------------------- 1 pps
        if self.pps.terminal():
            line = self.pps.terminal().split("/")[-1]
            try:
                signal_pin = pin_of(line)
                add("1 pps", line, "signal", line,
                    f"latches scans on counter {self.pps.counter()}",
                    pin=signal_pin)
                add("1 pps", line, "return", "D GND",
                    pin=nearest_ground(signal_pin, "D GND"))
            except KeyError:
                add("1 pps", line, "signal", line, "internal route, no pin")
        else:
            notes.append("1 pps    not set - no atomic time axis. "
                         "daq.pps.terminal('/Dev1/PFI9') (terminal 83)")

        # ----------------------------------------------------- analog output
        for channel in self.ao.active:
            n = channel.index
            name = channel.short_name
            if channel.role() == "wave":
                state = "running" if self.ao.running() else "stopped"
                note = (f"{self.ao.shape()} {self.ao.freq():g} Hz, "
                        f"{self.ao.amp():g} V  [{state}]")
                role = "ao wave"
            else:
                note = f"held at {channel.dc():+g} V"
                role = "ao dc"
            signal_pin = pin_of(f"AO {n}")
            add(role, name, "signal", f"AO {n}", note, pin=signal_pin)
            add(role, name, "return", "AO GND",
                pin=nearest_ground(signal_pin, "AO GND"))
        if not self.ao.active:
            notes.append("outputs  none configured")

        # ---------------------------------------------------------- triggers
        for role, terminal in (("ai trigger", self.ai.trigger()),
                               ("ao trigger", self.ao.trigger())):
            if not terminal:
                continue
            line = terminal.split("/")[-1]
            try:
                signal_pin = pin_of(line)
                add(role, line, "signal", line, terminal, pin=signal_pin)
                add(role, line, "return", "D GND",
                    pin=nearest_ground(signal_pin, "D GND"))
            except KeyError:
                add(role, line, "signal", line, "internal route, no pin")
        if not self.ai.trigger():
            notes.append("ai trig  none - acquisition starts on task.start()")

        if verbose:
            self._print_wiring(rows, notes)
        return rows

    def _print_wiring(self, rows, notes):
        columns = ["role", "channel", "connection", "terminal", "signal",
                   "note"]
        header = {c: c for c in columns}
        width = {c: max(len(header[c]),
                        max((len(str(r[c])) for r in rows), default=0))
                 for c in columns}

        print(f"{self.name}: {self.device}")
        print("  " + "  ".join(f"{header[c]:<{width[c]}}" for c in columns)
              .rstrip())
        print("  " + "  ".join("-" * width[c] for c in columns).rstrip())
        for row in rows:
            cells = []
            for c in columns:
                value = "" if row[c] is None else str(row[c])
                cells.append(f"{value:>{width[c]}}" if c == "terminal"
                             else f"{value:<{width[c]}}")
            print("  " + "  ".join(cells).rstrip())
        for note in notes:
            print(f"  {note}")
            
    # ============================================================ long runs
    def long_run(self, outdir, hours=None, rotate_minutes=None, restart=True,
                 background=False, live_decimate=100, live_seconds=60,
                 to_hdf5=False, require_pps=True, verbose=True):
        """Record every enabled AI channel continuously, for hours or weeks.

        See _longrun.py for the on-disk layout and why it is that way. Stop
        any time with the interrupt button - the current segment is closed and
        recorded.

        WHEN DOES `hours` START? At the TRIGGER, not at this call. The length
        is counted in SCANS - hours x 3600 x rate - and with ai.trigger set the
        sample clock does not tick until its edge arrives, so no scans
        accumulate while the task waits. Ask for 10 minutes and you get 10
        minutes OF DATA however long the trigger takes to turn up; the wall
        clock simply runs longer.

        The corollary: if the trigger never arrives, nothing is ever recorded.
        The read times out after 60 s, which counts as a DaqError, so with
        restart=True the run logs a gap and tries again - forever. Watch
        run.status()['seconds'] stay at 0 and you are waiting on a trigger
        that is not coming. On a DAQmx error the run restarts and the gap goes in the
        manifest rather than being silently spliced.

        background=True runs it in a thread and returns a LongRun handle, so
        this process can also drive the OPX. The DAQ and QM each drain their
        own buffer; neither waits on the other.

        live_decimate and live_seconds size the little in-RAM buffer that
        live_preview() reads - they do not affect what is recorded in any way.

            live_decimate   how many raw scans go into one summary block. Each
                            block contributes TWO points, its min and its max,
                            so the buffer holds 2/live_decimate of the data:
                            at 100, 500 points per second instead of 25,000.
                            Smaller means a finer picture and more memory.
                            0 disables the live buffer entirely.
            live_seconds    how far back it reaches. The deque holds
                            live_seconds/0.2 chunks and throws away the oldest,
                            so memory is fixed no matter how long the run is -
                            60 s at 25 kS/s is about 240 kB.

        The buffer is a HEALTH CHECK, not a data path: one channel, summarised.
        To look at the measurement, read the files with livescope.
        """
        outdir = Path(outdir)
        outdir.mkdir(parents=True, exist_ok=True)

        # ONE source of truth. There is deliberately no datatype argument
        # here: the format belongs to the channel configuration, and a run
        # that could be told "float32" while the channels were set up as
        # uint32 would write codes into a file claiming to hold volts.
        datatype = self.ai.datatype()

        use_pps = bool(self.pps.terminal())
        use_marker = bool(self.marker.terminal())
        if not use_pps and require_pps:
            raise ValueError(
                "pps.terminal is not set. Over a day the board's clock drifts "
                "~4 s; the 1 pps edges are what make the time axis meaningful. "
                "Set daq.pps.terminal('/Dev1/PFI9') (screw terminal 83), or "
                "pass require_pps=False if you are testing on the bench and "
                "do not care about the time axis.")
        if not self.ai.active:
            raise ValueError(
                "no analog input is enabled - there is nothing to record. "
                "Try daq.ai.enable('ai0').")

        # Both modes: a stop() left over from an earlier run would otherwise
        # end this one after its first chunk.
        self._stop.clear()
        args = (outdir, hours, rotate_minutes, restart, live_decimate,
                live_seconds, to_hdf5, verbose, datatype, use_pps, use_marker)
        if background:
            return LongRun(self, lambda: self._record(*args), outdir)
        return self._record(*args)

    def _record(self, outdir, hours, rotate_minutes, restart, live_decimate,
                live_seconds, to_hdf5, verbose, datatype, use_pps, use_marker):
        """long_run's acquisition loop, after validation."""
        channels = [c.short_name for c in self.ai.active]
        rate, conv_rate = self.ai.actual_rate(), self.ai.conv_rate()
        # None = never rotate: ONE file per channel for the whole run.
        # Rotation exists so a closed segment can be archived or compressed
        # while the run continues, and so a filesystem problem costs one
        # segment instead of everything. Neither matters for a short run.
        rotate_scans = (None if rotate_minutes is None else int(round(rotate_minutes * 60 * rate)))
        stop_scans = None if hours is None else int(round(hours * 3600 * rate))

        if verbose:
            gb_day = rate * DTYPE_OF[datatype].itemsize * len(channels) * 86400 / 1e9
            print(f"long run -> {outdir}")
            rotation = ("one file per channel" if rotate_minutes is None
                        else f"rotating every {rotate_minutes} min")
            stored = ("float32 volts" if datatype == "float32"
                      else f"{datatype} ADC codes")
            print(f"  {rate:,.3f} S/s x {len(channels)} channel(s) "
                  f"{channels}, {stored}, {rotation}")
            print(f"  {gb_day:.1f} GB/day, {gb_day * 7:.0f} GB/week")
            print("  interrupt to stop cleanly")

        # Rolling decimated view for live plotting; one entry per chunk.
        # One deque entry per acquisition chunk, so the length has to be in
        # chunks. Use the SAME chunk size acquire_chunks computes, or the
        # buffer holds the wrong number of seconds at low rates.
        chunk_scans = max(100, int(rate // 5))          # ~0.2 s of data
        chunk_seconds = chunk_scans / rate
        self._live = deque(maxlen=max(1, int(live_seconds / chunk_seconds)))
        self._live_rate = rate

        # Convert to HDF5 in a background thread, so the acquisition is not slowed
        convert_q = queue.Queue() if to_hdf5 else None
        if convert_q is not None:
            threading.Thread(target=_hdf5_worker, args=(convert_q, verbose),daemon=True).start()
            
        writer = SegmentWriter(outdir, channels, rate, rotate_scans,
                               convert_q=convert_q, verbose=verbose,
                               datatype=datatype)
        # Only now: SegmentWriter refuses a folder holding an earlier run,
        # and writing first would have overwritten that run's run.json.
        (outdir / "run.json").write_text(json.dumps(self.describe(), indent=2, default=str))
        # THE HEADER HAS TO CARRY THE FORMAT. A .f32 and a .i32 are both four
        # bytes a sample and neither says what it is; and raw codes without
        # the range and the polynomial that produced them are unreadable. The
        # scaling comes from describe(), which reads it back from the hardware.
        ai_info = self.describe().get("ai", {})
        writer.log({"event": "start", "channels": channels,
                    "nominal_rate": rate, "conv_rate": conv_rate,
                    "datatype": datatype,
                    "scaling": {c["name"]: {k: c[k] for k in
                                            ("v_min_actual", "v_max_actual",
                                             "bits", "scaling_coeff",
                                             "raw_justification") if k in c}
                                for c in ai_info.get("channels", [])},
                    "wall": time.time()})

        n = 0   # scans written so far, across all segments. 
        chunks = None                # the live generator, closed in the finally
        arm_on_start = True          # see the acquire_chunks call below
        resuming = False             # True until the first chunk after a gap
        last_wall = None             # wall time of the last chunk written
        stopped = {}                 # stampers that gave up: {name: error}
        stampers = [s for s, on in ((self.pps, use_pps),
                                    (self.marker, use_marker)) if on]

        def stamper_stopped(name, error):
            stopped[name] = error
            writer.log({"event": "stamper_stopped", "name": name,
                        "error": error, "sample": n, "wall": time.time()})
        if use_marker:
            self.marker.start()   # before the AI task, same as the counter below
        if use_pps:
            self.pps.start()      # before the AI task: it counts ai/SampleClock
        elif verbose:
            print("  NO 1 pps - the time axis will be the board's own clock")
        try:
            while stop_scans is None or n < stop_scans:
                try:
                    # start_armed only on the FIRST task. A restart after a gap
                    # builds a new one, and firing _on_armed again would launch
                    # a second QM job on top of the one already running. If you
                    # need the opposite - something re-emitted so a restarted
                    # task sees its trigger - do it in the gap handler below,
                    # where you know a gap happened. See set_on_armed.
                    chunks = self.ai.acquire_chunks(duration=None, start_armed=arm_on_start, datatype=datatype) # this is a generator, so it does not block until the whole run is done
                    arm_on_start = False
                    for _, chunk in chunks:
                        if resuming:
                            # before this chunk's edges are written: the resume
                            # line records where the new counters' entries begin
                            writer.resume(n, len(chunk[channels[0]]))
                            resuming = False
                        if n == 0:
                            # WHEN THE TRIGGER FIRED, as well as it can be
                            # known. The "start" line above is written while
                            # the task is still being configured; with a start
                            # trigger the clock does not run until the edge
                            # arrives, which may be seconds later. This line is
                            # written when the FIRST chunk comes back, so the
                            # trigger fired about one chunk earlier.
                            #
                            # Tens of milliseconds of accuracy - useless for
                            # timing, which is what the 1 pps is for, but
                            # ample to identify WHICH atomic second the record
                            # begins in, and so to line the run up against
                            # anything else with a clock.
                            first_len = len(chunk[channels[0]])
                            writer.log({"event": "first_scan", "scan": 0,
                                        "wall": time.time(),
                                        "chunk_scans": first_len,
                                        "trigger": self.ai.trigger(),
                                        "note": "trigger fired approx "
                                                "chunk_scans/nominal_rate "
                                                "before this wall time"})
                        n += writer.write(chunk, n)
                        if use_pps:
                            writer.write_edges(self.pps.collect())
                        if use_marker:
                            writer.write_marks(self.marker.collect())

                        if live_decimate:
                            self._append_live(chunk, channels[0], n, live_decimate)

                        for s in stampers:
                            if s.stopped_error and s.short_name not in stopped:
                                stamper_stopped(s.short_name, s.stopped_error)

                        last_wall = time.time()
                        self._run_state = {"scans": n, "seconds": n / rate, "segment": writer.index, "channels": channels,"wall": last_wall, "stamper_stopped": dict(stopped)}

                        if self._stop.is_set():
                            if verbose:
                                print(f"\n  stopped at {n / rate:,.1f} s")
                            break
                        if stop_scans is not None and n >= stop_scans:
                            break
                except KeyboardInterrupt:
                    if verbose:
                        print(f"\n  stopped by user at {n / rate:,.1f} s")
                except (nidaqmx.errors.DaqError, RuntimeError, OSError) as e:
                    # Stop the old AI task FIRST (an OSError from the writer
                    # leaves it running) so stop_wall is when its clock - and
                    # the counters' count, frozen from here on - stopped.
                    # postprocess places the resumed block from that frozen
                    # count and stop_wall. last_wall (when scan n-1 was READ)
                    # is kept for old readers only: after an overflow the
                    # reader was a whole buffer, seconds, behind the clock.
                    if chunks is not None:
                        try:
                            chunks.close()
                        except Exception:   # a dead task must not end the run here
                            pass
                    writer.log({"event": "gap", "sample": n, "wall": time.time(), "stop_wall": time.time(), "last_wall": last_wall, "error": str(e).splitlines()[0]})
                    if not restart:
                        raise
                    if verbose:
                        print(f"\n  ERROR at {n / rate:,.1f} s: "
                              f"{str(e).splitlines()[0]}")
                        print("  restarting in 5 s - THERE IS A GAP HERE")
                    if self._stop.wait(5.0):
                        break
                    writer.rotate(n)   # a gap is always a file boundary
                    # The new AI task numbers its scans from 0 again, while
                    # the counters still count the old task's clock (which ran
                    # on past n into scans that were never read). Restart them
                    # with it, counting from n. What they latched so far is
                    # written first, in the old numbering, before the resume
                    # line's edge_index/mark_index.
                    for s, write in ((self.pps, writer.write_edges),
                                     (self.marker, writer.write_marks)):
                        if s not in stampers:
                            continue
                        s.stop()
                        latched = s.collect()
                        write(latched)
                        # pps edges during the 5 s wait all latch the count
                        # the old clock froze at: the last scan it clocked,
                        # which postprocess pairs with stop_wall
                        if (s is self.pps and len(latched) > 1
                                and latched[-1] == latched[-2]):
                            writer.log({"event": "frozen", "sample": n,
                                        "count": int(latched[-1])})
                        try:
                            s.start(base=n)
                            stopped.pop(s.short_name, None)
                        except Exception as err:   # run on without it
                            stamper_stopped(s.short_name, str(err).splitlines()[0])
                    resuming = True
                    continue           # back into the acquisition loop
                break                  # the chunk loop ended on its own terms
        finally:
            # Every exit from the chunk loop is a break, which leaves the
            # generator SUSPENDED at its yield with the AI task still open and
            # still sampling. It would be cleaned up when `chunks` goes out of
            # scope - but that is refcounting doing us a favour, and an
            # exception propagating here keeps the frame alive in its
            # traceback, so the task would outlive the run. Close it
            # explicitly: that raises GeneratorExit at the yield, which runs
            # its finally, which stops the task. Producer first, then the
            # counter that timestamps it, then the files.
            if chunks is not None:
                chunks.close()
            if use_marker:
                self.marker.stop()
                writer.write_marks(self.marker.collect())
            if use_pps:
                self.pps.stop()
                # Whatever was still queued when the loop exited. stop() joins
                # the reader, so this is complete. Without it the last few
                # atomic seconds of every run were dropped on the floor - the
                # edges were latched, they just never reached the file.
                writer.write_edges(self.pps.collect())
            writer.close()

        if verbose:
            n_edges = (outdir / "edges.i64").stat().st_size // 8
            print(f"\ndone: {n:,} scans ({n / rate / 3600:.2f} h) on "
                  f"{len(channels)} channel(s), {n_edges:,} pps edges")
        return outdir

    def _append_live(self, chunk, channel, n_after, decimate):
        """Keep a decimated summary of one channel for live_preview().

        The MIN and MAX of each block - two points per block - not every Nth
        sample. Striding is undersampling: at decimate=100 a 25 kS/s stream
        becomes 250 S/s, so a 100 Hz square wave arrives with 2.5 samples per
        period and renders as ragged nonsense with the wrong duty cycle, while
        the data on disk is perfect. The extremes of each block cost the same
        to compute and cannot lie about the envelope - the same reason
        livescope draws min/max columns.

        The two points are placed at the start and middle of their block, so
        the line spans the block instead of jumping between neighbours.
        """
        y = chunk[channel]
        n_before = n_after - len(y)
        n_blocks = len(y) // decimate
        if n_blocks == 0:
            return
        block = y[:n_blocks * decimate].reshape(n_blocks, decimate)

        values = np.empty(n_blocks * 2, dtype=np.float32)
        values[0::2] = block.min(axis=1)
        values[1::2] = block.max(axis=1)

        starts = n_before + np.arange(n_blocks) * decimate
        index = np.repeat(starts, 2) + np.tile([0, decimate // 2], n_blocks)
        self._live.append((index, values))

    def live_preview(self, channel=None):
        """(seconds, volts) for the recent past of a running long_run().

        WHERE THE LIVE DATA IS. There are two answers, and picking the wrong
        one is the usual confusion:

          THIS - a deque in RAM (self._live), holding the last `live_seconds`
          (default 60) of the FIRST enabled channel, decimated by
          `live_decimate` (default 100, so 250 points/s instead of 25,000).
          It is a health check: is there a signal, is it the right size, is it
          still going. Nothing more. It is bounded on purpose - an unbounded
          live buffer is just a slow memory leak with a week to work in.

          THE FILE - everything. Every channel, every sample, flushed about
          five times a second, so the bytes are on disk within 200 ms of being
          measured. To LOOK at a run - scroll back an hour, zoom, hunt for
          events - read the file, do not read this. That is what livescope.py
          does, and it can do it from another process or another machine
          because it never touches the DAQ:

              from livescope import LiveScope
              LiveScope(outdir, channel="ai0", width=5.0).show()

        So: this for "is it alive", the file for "what did it measure".

            run = daq.long_run(outdir, background=True)
            while run.alive:
                t, y = daq.live_preview()
                ax.clear(); ax.plot(t, y); display(fig)
                time.sleep(1)

        Safe to call from another thread while the acquisition runs - it only
        copies the deque, and the writer only appends to it.
        """
        items = list(self._live)
        if not items or not self._live_rate:
            return np.array([]), np.array([])
        index = np.concatenate([i for i, _ in items])
        values = np.concatenate([v for _, v in items])
        return index / self._live_rate, values

    # ========================================================== metadata
    def describe(self):
        """Everything needed to reconstruct and interpret a recording.

        NOT called metadata(): QCoDeS gives every Metadatable a `metadata`
        dict attribute in __init__, which shadows a method of the same name.
        (v1 defines USB6289.metadata() and long_run() calls it - worth
        checking, it should raise TypeError: 'dict' object is not callable.)
        """
        try:
            dev = nidaqmx.system.Device(self.device)
            hw = {"product_type": dev.product_type,
                  "serial": hex(dev.serial_num),
                  "simulated": bool(dev.is_simulated),
                  "driver_version": str(
                      nidaqmx.system.System.local().driver_version)}
        except Exception:
            hw = {"product_type": None, "serial": None,
                  "simulated": None, "driver_version": None}

        out = {"device": self.device, "hardware": hw}
        for key in ("ai", "pps", "ao", "marker"):
            module = getattr(self, key, None)
            if module is not None and hasattr(module, "describe"):
                out[key] = module.describe()
        return out

    # ============================================================== infra
    def close(self):
        """Submodules have no close() hook - tear them down from here, or a
        DAQmx task is left holding a pin at its last voltage and the pps
        reader thread outlives the instrument."""
        for teardown in ("ao.stop", "pps.stop", "marker.stop"):
            module, method = teardown.split(".")
            target = getattr(self, module, None)
            if target is not None:
                try:
                    getattr(target, method)()
                except Exception:
                    pass
        super().close()

    def get_idn(self):
        try:
            dev = nidaqmx.system.Device(self.device)
            return {"vendor": "National Instruments",
                    "model": dev.product_type,
                    "serial": hex(dev.serial_num),
                    "firmware": str(
                        nidaqmx.system.System.local().driver_version)}
        except Exception:
            return {"vendor": "National Instruments", "model": "USB-6289",
                    "serial": None, "firmware": None}
