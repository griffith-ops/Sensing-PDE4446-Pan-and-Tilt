#!/usr/bin/env python3
"""
Turn a measurement log written by pan_tilt_tracker.py (key l, or --log FILE) into numbers and plots.

  python3 plot_log.py logs/NAME.csv                 print the statistics and show the plots
  python3 plot_log.py logs/NAME.csv --save out.png  save the plots instead of showing them
  python3 plot_log.py logs/NAME.csv --no-plot       statistics only

The statistics are the measurements the coursework asks for in the README: centring error, frame rate,
latency, how smooth the commands are, and what the Kalman filter did.
"""

import argparse
import csv
import math
import sys

import numpy as np


def load(path):
    """Read the CSV into a dict of numpy arrays (blank cells become NaN) plus the text columns."""
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        raise SystemExit("%s has no data rows" % path)
    text = {"object": [r["object"] for r in rows], "state": [r["state"] for r in rows],
            "source": [r.get("source", "detector" if r["det_x"] != "" else "none") for r in rows]}   # old logs have no source
    numbers = {}
    for col in rows[0]:
        if col in text or col == "source":
            continue
        numbers[col] = np.array([float(r[col]) if r[col] != "" else math.nan for r in rows])
    return numbers, text


def pct(a, q):
    a = a[~np.isnan(a)]
    return float(np.percentile(a, q)) if len(a) else math.nan


def stat_block(title, d, text, sel):
    """Print the statistics of the frames selected by the boolean array sel."""
    t = d["t"][sel]
    n = int(sel.sum())
    state = np.array(text["state"])[sel]
    dur = float(t[-1] - t[0]) if n > 1 else 0.0
    det = ~np.isnan(d["det_x"][sel])
    err_px = d["err_px"][sel]
    ex, ey = d["err_x"][sel], d["err_y"][sel]
    print("=" * 66)
    print(title)
    print("=" * 66)
    print("Frames: %d    Duration: %.1f s" % (n, dur))
    print("Object found (TRACKING):          %5.1f %%" % (100.0 * np.mean(state == "TRACKING")))
    print("Bridged by the Kalman filter:     %5.1f %%   (COASTING frames, object not seen)" % (100.0 * np.mean(state == "COASTING")))
    print("Not found (rig holds):            %5.1f %%" % (100.0 * np.mean(state == "SEARCHING")))
    print("Returning to the centre:          %5.1f %%   (object lost, rig driving back to pan 0 / tilt 0)" % (100.0 * np.mean(state == "RETURNING")))
    source = np.array(text["source"])[sel]
    print("Position came from:               detector %.1f %%   CamShift %.1f %%   nothing %.1f %%"
          % (100.0 * np.mean(source == "detector"), 100.0 * np.mean(source == "camshift"), 100.0 * np.mean(source == "none")))

    print("\nCentring error of the detected object (frames where it was seen)")
    if det.any():
        print("  distance from the frame centre:  mean %.1f px   RMS %.1f px   95th percentile %.1f px"
              % (np.nanmean(err_px), math.sqrt(np.nanmean(err_px ** 2)), pct(err_px, 95)))
        print("  pan  (x) error, -1..+1:          mean |e| %.3f   RMS %.3f" % (np.nanmean(np.abs(ex)), math.sqrt(np.nanmean(ex ** 2))))
        print("  tilt (y) error, -1..+1:          mean |e| %.3f   RMS %.3f" % (np.nanmean(np.abs(ey)), math.sqrt(np.nanmean(ey ** 2))))
    else:
        print("  the object was never detected")

    print("\nSpeed")
    print("  frame rate:   mean %.1f fps   minimum %.1f fps" % (np.nanmean(d["fps"][sel]), np.nanmin(d["fps"][sel])))
    lat = d["proc_ms"][sel]
    print("  latency (detection -> command, processing only):  mean %.1f ms   95th percentile %.1f ms   max %.1f ms"
          % (np.nanmean(lat), pct(lat, 95), np.nanmax(lat)))

    sent = d["sent"][sel] > 0
    print("\nCommands to the rig")
    print("  sent: %d   (%.1f per second)" % (sent.sum(), sent.sum() / dur if dur > 0 else 0))
    pan, tilt = d["pan"][sel][sent], d["tilt"][sel][sent]
    if len(pan) > 1:
        step = np.hypot(np.diff(pan), np.diff(tilt))
        print("  size of each step (smoothness):  mean %.4f   largest %.4f   (rig units, -1..+1)" % (step.mean(), step.max()))
    print("  range used:   pan %+.2f .. %+.2f     tilt %+.2f .. %+.2f"
          % (np.nanmin(d["pan"][sel]), np.nanmax(d["pan"][sel]), np.nanmin(d["tilt"][sel]), np.nanmax(d["tilt"][sel])))

    print("\nEffect of the Kalman filter (frame-to-frame movement of the position, in pixels)")
    both = det & ~np.isnan(d["est_x"][sel])
    raw = np.hypot(np.diff(d["det_x"][sel]), np.diff(d["det_y"][sel]))
    est = np.hypot(np.diff(d["est_x"][sel]), np.diff(d["est_y"][sel]))
    ok = ~np.isnan(raw) & ~np.isnan(est)                       # consecutive frames where both exist
    if ok.sum() > 1:
        print("  raw detection:   mean %.2f px   95th percentile %.2f px" % (raw[ok].mean(), pct(raw[ok], 95)))
        print("  Kalman estimate: mean %.2f px   95th percentile %.2f px" % (est[ok].mean(), pct(est[ok], 95)))
        print("  -> the estimate moves %.0f %% as much as the raw detection" % (100.0 * est[ok].mean() / max(raw[ok].mean(), 1e-9)))
    else:
        print("  not enough frames with a detection")
    missed = np.array(state) == "COASTING"
    print("  missed frames bridged by the prediction: %d" % missed.sum())
    print()


def make_plots(d, text, title, save=None):
    import matplotlib
    if save:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    t = d["t"]
    fig, ax = plt.subplots(4, 1, figsize=(10, 10), sharex=True)
    fig.suptitle(title)

    ax[0].plot(t, d["err_x"], label="pan error (x)")
    ax[0].plot(t, d["err_y"], label="tilt error (y)")
    ax[0].axhline(0, color="grey", lw=0.5)
    ax[0].set_ylabel("centring error\n(-1..+1)")
    ax[0].legend(loc="upper right")

    sent = d["sent"] > 0
    ax[1].step(t[sent], d["pan"][sent], where="post", label="pan command")
    ax[1].step(t[sent], d["tilt"][sent], where="post", label="tilt command")
    ax[1].set_ylabel("command sent\n(-1..+1)")
    ax[1].legend(loc="upper right")

    ax[2].plot(t, d["det_x"], ".", ms=3, color="tab:red", label="raw detection x")
    ax[2].plot(t, d["est_x"], "-", color="tab:blue", label="Kalman estimate x")
    coasting = np.array(text["state"]) == "COASTING"
    ax[2].plot(t[coasting], d["est_x"][coasting], "o", ms=4, color="tab:orange", label="bridged by Kalman (not seen)")
    cam = np.array(text["source"]) == "camshift"
    if cam.any():
        ax[2].plot(t[cam], d["det_x"][cam], "s", ms=4, color="tab:purple", label="found by CamShift")
    ax[2].set_ylabel("x position (px)")
    ax[2].legend(loc="upper right")

    ax[3].plot(t, d["fps"], label="frame rate (fps)")
    ax3b = ax[3].twinx()
    ax3b.plot(t, d["proc_ms"], color="tab:green", lw=0.8, label="latency (ms)")
    ax[3].set_ylabel("fps")
    ax3b.set_ylabel("latency (ms)")
    ax[3].set_xlabel("time (s)")
    ax[3].legend(loc="upper left")
    ax3b.legend(loc="upper right")

    fig.tight_layout()
    if save:
        fig.savefig(save, dpi=120)
        print("Plots saved to", save)
    else:
        plt.show()


def main():
    parser = argparse.ArgumentParser(description="Statistics and plots from a tracker log file.")
    parser.add_argument("log", help="CSV file from pan_tilt_tracker.py")
    parser.add_argument("--save", metavar="PNG", help="save the plots to this file instead of showing them")
    parser.add_argument("--no-plot", action="store_true", help="print the statistics only")
    args = parser.parse_args()

    d, text = load(args.log)
    objects = list(dict.fromkeys(text["object"]))              # in order of first appearance
    everything = np.ones(len(d["t"]), bool)
    for name in objects:
        stat_block("%s   (%s)" % (name, args.log), d, text, np.array(text["object"]) == name)
    if len(objects) > 1:
        stat_block("All objects together", d, text, everything)

    if not args.no_plot:
        try:
            make_plots(d, text, "%s  (%s)" % (", ".join(objects), args.log), args.save)
        except ImportError:
            print("matplotlib is not installed, so no plots (pip install matplotlib). The statistics above are complete.")


if __name__ == "__main__":
    main()
