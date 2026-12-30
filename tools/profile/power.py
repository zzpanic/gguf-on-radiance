#!/usr/bin/env python3
"""tools/profile/power.py [SECONDS]: is the card held back by power or heat? Reads its sensors ten times a second (default 60); changes nothing.

Ends early on SIGTERM with what it has. Run it beside a served load, not a bench: short benches run on a cool card with power to spare. Busy samples only, in fifths by power."""
import glob
import signal
import sys
import time


def read(p):
    return open(p).read().strip()


def main():
    stop = []
    signal.signal(signal.SIGTERM, lambda *_: stop.append(1))
    dev = next((d.rsplit("/", 1)[0] for d in sorted(glob.glob("/sys/class/drm/card*/device/pp_dpm_fclk"))), None)
    if not dev:
        sys.exit("no amdgpu card")
    hw = next(iter(sorted(glob.glob(dev + "/hwmon/hwmon*"))), None)
    if not hw:
        sys.exit("no hwmon sensors under " + dev)
    temps = {read(f): f.replace("_label", "_input") for f in glob.glob(hw + "/temp*_label")}
    power = next(iter(sorted(glob.glob(hw + "/power1_average") + glob.glob(hw + "/power1_input"))), None)
    if not power:
        sys.exit("no power1_average/power1_input under " + hw)
    names = sorted(temps)
    cap, rows, end = int(read(hw + "/power1_cap")) / 1e6, [], time.time() + float(sys.argv[1] if len(sys.argv) > 1 else 60)
    while time.time() < end and not stop:
        rows.append([int(read(power)) / 1e6, int(read(dev + "/gpu_busy_percent")), int(read(hw + "/freq1_input")) / 1e6]
                    + [int(read(temps[n])) / 1e3 for n in names])
        time.sleep(.1)
    busy = sorted(r for r in rows if r[1] >= 80)
    print(f"limit {cap:.0f} W; {len(rows)} samples, {len(busy)} busy")
    for n in names:
        try:
            print(f"  {n}: critical at {int(read(temps[n].replace('_input', '_crit'))) / 1e3:.0f} C")
        except OSError:
            pass
    if len(busy) < 5:
        return
    print("fifth     W  busy%  core MHz  " + "  ".join(f"{n} C" for n in names))
    for i in range(5):
        s = [sum(c) / len(c) for c in zip(*busy[i * len(busy) // 5:(i + 1) * len(busy) // 5])]
        print(f"{i + 1}      {s[0]:5.0f}  {s[1]:5.0f}  {s[2]:8.0f}  " + "  ".join(f"{v:{len(n) + 2}.0f}" for n, v in zip(names, s[3:])))
    mean = sum(r[0] for r in busy) / len(busy)
    print(f"mean {mean:.0f} W, {sum(r[2] for r in busy) / len(busy):.0f} MHz while busy: " + ("at the power limit, so less arithmetic can also raise the clock" if mean > .95 * cap else "under the power limit"))


main()
