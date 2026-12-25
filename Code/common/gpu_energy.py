"""
GPU energy measurement for the SLM benchmark.

Design (see paper, Section "Energy measurement"):

* The NVML cumulative energy counter (nvmlDeviceGetTotalEnergyConsumption, mJ)
  is the primary source.  On the L40S it only *refreshes* about every
  ~100 ms, so a single short generation (MMLU/PIQA, ~5-50 ms) either sees
  no counter update (0 J) or one whole update (~2x the true value).  That is
  why the per-sample numbers of the first run were bimodal and 46-48 % zero.

* We therefore never read the counter around a single sample.  Samples are
  still executed one at a time (batch size 1), but energy is read over an
  *energy window* that spans many consecutive samples of the same
  (model, dataset, run, scoring method).  A window is closed once it has
  lasted at least ``min_window_s`` seconds (default 5 s, i.e. >= 50 counter
  refreshes) or when the dataset ends.

* Window boundaries are *aligned to counter refreshes*: before opening and
  before closing a window we spin until the counter value changes and take
  the timestamp of that change.  The counter delta then corresponds to a
  known time interval [t_open, t_close] instead of an interval that is
  uncertain by up to one refresh period at each end.

* Idle correction is applied to the window total, never per sample, and is
  never clipped:  E_net = (C_close - C_open) - P_idle * (t_close - t_open).

* The window's net energy is then attributed back to the individual samples
  (so per-sample distributions still exist) in proportion to each sample's
  *excess* energy estimated from high-rate power polling over the sample's
  own [start, end] interval (``power`` attribution).  If instantaneous power
  is not available the attribution falls back to each sample's share of the
  active (generation) time (``time`` attribution).  The window total is
  exact by construction (sum of attributed energies == window net energy);
  only the split between samples inside one window is approximated.
"""

import threading
import time
from typing import Dict, List, Optional, Tuple

try:
    import pynvml

    _NVML_AVAILABLE = True
except ImportError:  # pragma: no cover - only on machines without NVML
    pynvml = None
    _NVML_AVAILABLE = False


# --------------------------------------------------------------------------
# Low-level NVML access
# --------------------------------------------------------------------------
class GPUMonitor:
    """Thin wrapper around NVML: counter reads, power polling, idle baseline."""

    def __init__(self, device_index: int = 0, poll_interval_s: float = 0.01):
        self.device_index = device_index
        self.poll_interval_s = poll_interval_s
        self._handle = None
        self._name = "unknown"
        self.counter_supported = False
        self.instant_power_supported = False
        self.counter_update_period_s: Optional[float] = None

        # power polling state
        self._stop_evt = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._lock = threading.Lock()
        self._t: List[float] = []
        self._p: List[float] = []  # watts
        self._u: List[float] = []  # GPU utilisation %

        if not _NVML_AVAILABLE:
            print("pynvml not installed: GPU energy will not be measured.")
            return
        try:
            pynvml.nvmlInit()
            self._handle = pynvml.nvmlDeviceGetHandleByIndex(device_index)
            name = pynvml.nvmlDeviceGetName(self._handle)
            self._name = name.decode() if isinstance(name, bytes) else name
        except Exception as e:  # pragma: no cover
            print(f"NVML init failed, GPU energy will not be measured: {e}")
            self._handle = None
            return

        try:
            pynvml.nvmlDeviceGetTotalEnergyConsumption(self._handle)
            self.counter_supported = True
        except Exception as e:
            print(f"GPU energy counter not supported ({e}); falling back to power integration.")

        self._fid_instant = getattr(pynvml, "NVML_FI_DEV_POWER_INSTANT", None)
        if self._fid_instant is not None:
            try:
                self._read_instant_power_w()
                self.instant_power_supported = True
            except Exception:
                self.instant_power_supported = False

        print(
            f"GPU: {self._name} | energy counter: {self.counter_supported} | "
            f"instantaneous power field: {self.instant_power_supported}"
        )

    # ---------------- properties ----------------
    @property
    def available(self) -> bool:
        return self._handle is not None

    @property
    def gpu_name(self) -> str:
        return self._name

    # ---------------- raw reads ----------------
    def read_counter_mj(self) -> int:
        return int(pynvml.nvmlDeviceGetTotalEnergyConsumption(self._handle))

    def _read_instant_power_w(self) -> float:
        vals = pynvml.nvmlDeviceGetFieldValues(self._handle, [self._fid_instant])
        v = vals[0]
        if getattr(v, "nvmlReturn", 0) != 0:
            raise RuntimeError("instant power field returned an error")
        # value is reported in mW as an unsigned int
        return float(v.value.uiVal) / 1000.0

    def read_power_w(self) -> float:
        if self.instant_power_supported:
            return self._read_instant_power_w()
        return pynvml.nvmlDeviceGetPowerUsage(self._handle) / 1000.0

    def read_util(self) -> float:
        return float(pynvml.nvmlDeviceGetUtilizationRates(self._handle).gpu)

    # ---------------- counter tick alignment ----------------
    def wait_for_counter_tick(self, timeout_s: float = 1.0) -> Tuple[int, float]:
        """Spin until the energy counter changes value; return (value_mJ, time).

        The returned timestamp is the first moment we observed the new value,
        which is within one spin iteration (~tens of microseconds) of the
        refresh.  If the counter does not change within ``timeout_s`` the
        current value and time are returned (the GPU may be fully idle and
        the counter not advancing)."""
        start_val = self.read_counter_mj()
        t_start = time.perf_counter()
        while True:
            v = self.read_counter_mj()
            now = time.perf_counter()
            if v != start_val:
                return v, now
            if now - t_start > timeout_s:
                return v, now

    def probe_counter_update_period(self, duration_s: float = 2.0) -> Optional[float]:
        """Empirically measure how often the energy counter refreshes."""
        if not (self.available and self.counter_supported):
            return None
        changes = []
        last = self.read_counter_mj()
        t_end = time.perf_counter() + duration_s
        while time.perf_counter() < t_end:
            v = self.read_counter_mj()
            if v != last:
                changes.append(time.perf_counter())
                last = v
        if len(changes) < 3:
            self.counter_update_period_s = None
        else:
            diffs = sorted(b - a for a, b in zip(changes, changes[1:]))
            self.counter_update_period_s = diffs[len(diffs) // 2]
        print(f"Energy counter refresh period (median): {self.counter_update_period_s}")
        return self.counter_update_period_s

    # ---------------- background power polling ----------------
    def _poll_loop(self):
        while not self._stop_evt.is_set():
            try:
                t = time.perf_counter()
                p = self.read_power_w()
                u = self.read_util()
                with self._lock:
                    self._t.append(t)
                    self._p.append(p)
                    self._u.append(u)
            except Exception:
                pass
            # Event.wait returns immediately when stop is requested, so
            # stopping never waits out a sleep (the old 50 ms latency bug).
            self._stop_evt.wait(self.poll_interval_s)

    def start_polling(self):
        # poll_interval_s <= 0 disables polling (then attribution falls back to time shares);
        # used to check that the polling thread does not slow generation down.
        if not self.available or self._thread is not None or self.poll_interval_s <= 0:
            return
        with self._lock:
            self._t, self._p, self._u = [], [], []
        self._stop_evt.clear()
        self._thread = threading.Thread(target=self._poll_loop, daemon=True)
        self._thread.start()

    def stop_polling(self):
        if self._thread is None:
            return
        self._stop_evt.set()
        self._thread.join()
        self._thread = None

    def power_trace(self, t0: float, t1: float) -> Tuple[List[float], List[float], List[float]]:
        """Copy of the polled samples with t0 <= t <= t1."""
        with self._lock:
            idx = [i for i, t in enumerate(self._t) if t0 <= t <= t1]
            return (
                [self._t[i] for i in idx],
                [self._p[i] for i in idx],
                [self._u[i] for i in idx],
            )

    def drop_trace_before(self, t: float):
        """Free memory: forget polled samples older than t."""
        with self._lock:
            k = 0
            while k < len(self._t) and self._t[k] < t:
                k += 1
            if k:
                del self._t[:k], self._p[:k], self._u[:k]

    # ---------------- idle baseline ----------------
    def measure_idle_power(self, duration_s: float = 10.0, settle_s: float = 5.0) -> Dict:
        """Idle power with the model resident in memory and no kernels running.

        Waits ``settle_s`` so the GPU can leave the boosted clock state left
        over from the previous workload, then measures the counter over a
        tick-aligned interval of at least ``duration_s``."""
        out = {"idle_power_w": 0.0, "idle_method": "none", "idle_duration_s": 0.0}
        if not self.available:
            return out
        time.sleep(settle_s)
        if self.counter_supported:
            c0, t0 = self.wait_for_counter_tick()
            time.sleep(duration_s)
            c1, t1 = self.wait_for_counter_tick()
            dt = t1 - t0
            if dt > 0 and c1 > c0:
                out.update(
                    idle_power_w=(c1 - c0) / 1000.0 / dt,
                    idle_method="hw_counter",
                    idle_duration_s=dt,
                )
                return out
        # fallback: mean of polled power
        self.start_polling()
        t0 = time.perf_counter()
        time.sleep(duration_s)
        t1 = time.perf_counter()
        self.stop_polling()
        _, p, _ = self.power_trace(t0, t1)
        if p:
            out.update(idle_power_w=sum(p) / len(p), idle_method="power_polling", idle_duration_s=t1 - t0)
        return out

    def shutdown(self):
        self.stop_polling()
        if _NVML_AVAILABLE and self._handle is not None:
            try:
                pynvml.nvmlShutdown()
            except Exception:
                pass


# --------------------------------------------------------------------------
# Pure helpers (no NVML)
# --------------------------------------------------------------------------
def integrate_trace(ts: List[float], ps: List[float], t0: float, t1: float,
                    subtract_w: float = 0.0, positive_only: bool = True) -> float:
    """Trapezoidal integral of (P - subtract_w) over [t0, t1] from a sampled
    trace.  The trace is held constant outside its first/last sample.
    Returns joules."""
    if t1 <= t0:
        return 0.0
    if not ts:
        return 0.0

    def p_at(t):
        # linear interpolation, constant extrapolation
        if t <= ts[0]:
            return ps[0]
        if t >= ts[-1]:
            return ps[-1]
        lo, hi = 0, len(ts) - 1
        while hi - lo > 1:
            mid = (lo + hi) // 2
            if ts[mid] <= t:
                lo = mid
            else:
                hi = mid
        w = (t - ts[lo]) / (ts[hi] - ts[lo]) if ts[hi] > ts[lo] else 0.0
        return ps[lo] + w * (ps[hi] - ps[lo])

    pts = [t0] + [t for t in ts if t0 < t < t1] + [t1]
    total = 0.0
    for a, b in zip(pts, pts[1:]):
        pa = p_at(a) - subtract_w
        pb = p_at(b) - subtract_w
        if positive_only:
            pa, pb = max(pa, 0.0), max(pb, 0.0)
        total += 0.5 * (pa + pb) * (b - a)
    return total


def estimate_sensor_lag(trace_t: List[float], trace_p: List[float],
                        sample_intervals: List[Tuple[float, float]],
                        max_lag_s: float = 0.06, step_s: float = 0.002) -> float:
    """Delay of the power sensor relative to the true activity, estimated as
    the shift that maximises the correlation between the polled power and the
    0/1 'a sample is running' indicator.  NVML power readings are filtered
    inside the driver, so they can trail the workload by tens of ms."""
    if len(trace_t) < 10 or not sample_intervals:
        return 0.0
    starts = [a for a, _ in sample_intervals]
    ends = [b for _, b in sample_intervals]

    def active(t):
        # binary search over sorted, non-overlapping intervals
        lo, hi = 0, len(starts) - 1
        while lo <= hi:
            mid = (lo + hi) // 2
            if t < starts[mid]:
                hi = mid - 1
            elif t > ends[mid]:
                lo = mid + 1
            else:
                return 1.0
        return 0.0

    n = len(trace_p)
    mp = sum(trace_p) / n
    dp = [p - mp for p in trace_p]
    best_lag, best_c = 0.0, -2.0
    lag = 0.0
    while lag <= max_lag_s + 1e-12:
        ind = [active(t - lag) for t in trace_t]
        mi = sum(ind) / n
        num = sum(d * (x - mi) for d, x in zip(dp, ind))
        den = (sum(d * d for d in dp) * sum((x - mi) ** 2 for x in ind)) ** 0.5
        c = num / den if den > 0 else -2.0
        if c > best_c:
            best_c, best_lag = c, lag
        lag += step_s
    return best_lag


def attribute_window_energy(window_net_j: float, sample_intervals: List[Tuple[float, float]],
                            trace_t: List[float], trace_p: List[float], idle_w: float,
                            method: str = "power", lag_s: Optional[float] = None) -> Tuple[List[float], str]:
    """Split a window's net (idle-corrected) energy over its samples.

    method="power": weights = integral of (P - P_idle)+ over each sample's
                    own [start, end] interval, from the polled power trace.
    method="time":  weights = sample active durations.
    Falls back to "time" if the power weights are unusable (no trace or all
    zero).  The returned values always sum to ``window_net_j``."""
    n = len(sample_intervals)
    if n == 0:
        return [], method
    durations = [max(b - a, 0.0) for a, b in sample_intervals]
    weights = None
    used = method
    # Power weighting only helps if the trace resolves individual samples:
    # require the median sample to span at least two polling intervals.
    if method == "power" and len(trace_t) >= 2:
        gaps = sorted(b - a for a, b in zip(trace_t, trace_t[1:]))
        med_gap = gaps[len(gaps) // 2]
        med_dur = sorted(durations)[len(durations) // 2]
        if med_dur < 2 * med_gap:
            method = "time_coarse_trace"
    if method == "power" and len(trace_t) >= 2:
        if lag_s is None:
            lag_s = estimate_sensor_lag(trace_t, trace_p, sample_intervals)
        w = [integrate_trace(trace_t, trace_p, a + lag_s, b + lag_s, subtract_w=idle_w)
             for a, b in sample_intervals]
        if sum(w) > 0:
            weights = w
    if weights is None:
        used = "time_coarse_trace" if method == "time_coarse_trace" else "time"
        weights = durations if sum(durations) > 0 else [1.0] * n
    s = sum(weights)
    return [window_net_j * w / s for w in weights], used


# --------------------------------------------------------------------------
# Energy windows
# --------------------------------------------------------------------------
class EnergyWindowMeter:
    """Groups consecutive single-sample generations into energy windows.

    Usage per (model, dataset, run, scoring method):

        meter = EnergyWindowMeter(monitor, idle_w, min_window_s=5)
        for sample in samples:
            meter.ensure_open()
            t0 = perf_counter(); run(sample); sync(); t1 = perf_counter()
            meter.add_sample(row_dict, t0, t1)
            if meter.should_close():
                rows_done = meter.close()   # rows now carry energy columns
        rows_done = meter.close()
    """

    def __init__(self, monitor: Optional[GPUMonitor], idle_power_w: float,
                 min_window_s: float = 5.0, attribution: str = "power",
                 window_prefix: str = "w"):
        self.m = monitor
        self.idle_w = idle_power_w
        self.min_window_s = min_window_s
        self.attribution = attribution
        self.prefix = window_prefix
        self._counter = 0
        self._open = False
        self._rows: List[Dict] = []
        self._intervals: List[Tuple[float, float]] = []
        self._c0 = None
        self._t0 = None

    @property
    def enabled(self) -> bool:
        return self.m is not None and self.m.available

    def ensure_open(self):
        if self._open:
            return
        self._rows, self._intervals = [], []
        if self.enabled:
            self.m.start_polling()
            if self.m.counter_supported:
                self._c0, self._t0 = self.m.wait_for_counter_tick()
            else:
                self._c0, self._t0 = None, time.perf_counter()
        else:
            self._c0, self._t0 = None, time.perf_counter()
        self._open = True

    def add_sample(self, row: Dict, t_start: float, t_end: float):
        self._rows.append(row)
        self._intervals.append((t_start, t_end))

    def should_close(self) -> bool:
        return self._open and (time.perf_counter() - self._t0) >= self.min_window_s

    def close(self) -> List[Dict]:
        if not self._open:
            return []
        self._open = False
        rows = self._rows
        if not rows:
            if self.enabled:
                self.m.stop_polling()
            return []
        self._counter += 1
        wid = f"{self.prefix}{self._counter:05d}"

        source = "none"
        gross_j = 0.0
        if self.enabled and self.m.counter_supported:
            c1, t1 = self.m.wait_for_counter_tick()
            gross_j = (c1 - self._c0) / 1000.0
            source = "hw_counter_tick_aligned"
        else:
            t1 = time.perf_counter()
        dur = t1 - self._t0

        trace_t, trace_p, trace_u = ([], [], [])
        if self.enabled:
            self.m.stop_polling()
            trace_t, trace_p, trace_u = self.m.power_trace(self._t0, t1)
            if source == "none":
                gross_j = integrate_trace(trace_t, trace_p, self._t0, t1, positive_only=False)
                source = "power_integration"

        net_j = gross_j - self.idle_w * dur  # NOT clipped
        active_s = sum(b - a for a, b in self._intervals)
        lag_s = (estimate_sensor_lag(trace_t, trace_p, self._intervals)
                 if self.attribution == "power" else 0.0)
        per_sample, used = attribute_window_energy(
            net_j, self._intervals, trace_t, trace_p, self.idle_w, self.attribution, lag_s=lag_s
        )
        per_sample_time, _ = attribute_window_energy(
            net_j, self._intervals, [], [], self.idle_w, "time"
        )
        # gross energy attributed: each sample's net share + idle draw over its own active time
        for row, (a, b), e_net, e_time in zip(rows, self._intervals, per_sample, per_sample_time):
            d = b - a
            idx = [i for i, t in enumerate(trace_t) if a <= t <= b]
            p = [trace_p[i] for i in idx]
            u = [trace_u[i] for i in idx]
            tok = max(int(row.get("Input_Tokens", 0)) + int(row.get("Output_Tokens", 0)), 0)
            out_tok = max(int(row.get("Output_Tokens", 0)), 0)
            row.update(
                {
                    "Energy_Window_ID": wid,
                    "Window_Gross_Energy_J": round(gross_j, 6),
                    "Window_Net_Energy_J": round(net_j, 6),
                    "Window_Duration_s": round(dur, 6),
                    "Window_Active_s": round(active_s, 6),
                    "Window_Num_Samples": len(rows),
                    "GPU_Energy_Source": source,
                    "Energy_Attribution": used,
                    "Power_Sensor_Lag_ms": round(1000 * lag_s, 1) if used == "power" else "",
                    "Power_Samples_In_Window": len(trace_t),
                    "GPU_Idle_Power_Watts": round(self.idle_w, 3),
                    "GPU_Energy_Joules_IdleCorrected": round(e_net, 6),
                    "GPU_Energy_Joules_IdleCorrected_TimeAttr": round(e_time, 6),
                    # gross per-sample = net share + idle power over the sample's active time
                    "GPU_Energy_Joules": round(e_net + self.idle_w * d, 6),
                    "GPU_Energy_per_Token": round(e_net / tok, 8) if tok else 0.0,
                    "GPU_Energy_per_Output_Token": round(e_net / out_tok, 8) if out_tok else 0.0,
                    "GPU_Power_Watts": round(sum(p) / len(p), 2) if p else 0.0,
                    "GPU_Utilization_Percent": round(sum(u) / len(u), 1) if u else 0.0,
                }
            )
        return rows
