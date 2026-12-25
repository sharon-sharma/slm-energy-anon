"""Sidecar logger: records GPU temperature, clocks, power and throttle reasons once per
second while a benchmark job runs, so we can show whether the GPU ever slowed down
because of heat or a power cap.  It only reads NVML counters (negligible load) and does
not touch the benchmark code.

    python Code/tools/gpu_thermal_log.py --out thermal_<model>_<job>.csv &
"""
import argparse
import csv
import signal
import sys
import time
from datetime import datetime

try:
    import pynvml
except ImportError:
    print("pynvml not installed: no thermal log written.")
    sys.exit(0)

STOP = False


def _stop(*_):
    global STOP
    STOP = True


def _reasons(h):
    for name in ("nvmlDeviceGetCurrentClocksEventReasons", "nvmlDeviceGetCurrentClocksThrottleReasons"):
        fn = getattr(pynvml, name, None)
        if fn:
            try:
                return int(fn(h))
            except Exception:
                pass
    return -1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--interval", type=float, default=1.0)
    ap.add_argument("--device", type=int, default=0)
    args = ap.parse_args()
    signal.signal(signal.SIGTERM, _stop)
    signal.signal(signal.SIGINT, _stop)
    try:
        pynvml.nvmlInit()
        h = pynvml.nvmlDeviceGetHandleByIndex(args.device)
        name = pynvml.nvmlDeviceGetName(h)
        name = name.decode() if isinstance(name, bytes) else name
        max_sm = pynvml.nvmlDeviceGetMaxClockInfo(h, pynvml.NVML_CLOCK_SM)
    except Exception as e:
        print(f"NVML unavailable ({e}): no thermal log written.")
        return
    with open(args.out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["time", "gpu", "temp_c", "sm_clock_mhz", "max_sm_clock_mhz", "mem_clock_mhz",
                    "power_w", "util_pct", "throttle_mask"])
        while not STOP:
            try:
                w.writerow([datetime.now().isoformat(timespec="seconds"), name,
                            pynvml.nvmlDeviceGetTemperature(h, pynvml.NVML_TEMPERATURE_GPU),
                            pynvml.nvmlDeviceGetClockInfo(h, pynvml.NVML_CLOCK_SM), max_sm,
                            pynvml.nvmlDeviceGetClockInfo(h, pynvml.NVML_CLOCK_MEM),
                            round(pynvml.nvmlDeviceGetPowerUsage(h) / 1000.0, 1),
                            pynvml.nvmlDeviceGetUtilizationRates(h).gpu, _reasons(h)])
                f.flush()
            except Exception:
                pass
            time.sleep(args.interval)


if __name__ == "__main__":
    main()
