"""Visualize pose-only frozen windows in their full-drive and local camera frames."""

import argparse
from hashlib import sha256
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
import numpy as np


def plot(scope_path, poses_dir, destination):
    if destination.exists():
        raise FileExistsError(destination)
    scope = json.loads(scope_path.read_bytes())
    fig, axes = plt.subplots(2, 3, figsize=(11.4, 6.4), layout="constrained")
    local_tracks = []
    for i, (seq, window) in enumerate(scope["sequences"].items()):
        raw = (poses_dir/f"{seq}.txt").read_bytes()
        if sha256(raw).hexdigest() != scope["selection"]["poses"][seq]["sha256"]:
            raise ValueError(f"Official reference poses changed for {seq}")
        p = np.loadtxt(raw.splitlines()).reshape(-1, 3, 4)
        first, last = window["scans"]
        path = p[:, :, 3]
        track = path[first:last+1]
        local = (track-track[0]) @ p[first, :, :3]
        local_tracks.append(np.column_stack((local[:, 2], -local[:, 0])))
        main, zoom = axes[:, i]
        main.plot(path[:, 0], path[:, 2], color="#869396", lw=1, label="Full drive")
        main.plot(track[:, 0], track[:, 2], color="#BD4B1B", lw=2.2, label="Selected")
        main.set(title=f"KITTI {seq}  |  {first:06d}–{last:06d}", xlabel="Initial cam0 X (m)",
                 ylabel="Initial cam0 Z (m)", aspect="equal")
        if i == 0:
            main.legend(fontsize=8)
        xy = local_tracks[-1]
        zoom.plot(*xy.T, color="#006F73", lw=2.4)
        zoom.plot(*xy[0], marker="o", color="#222222", ms=5, label="Start")
        zoom.plot(*xy[-1], marker="x", color="#A63E0A", ms=7, label="End")
        zoom.set(title=f"{window['travel_m']:.1f} m travelled  |  {window['abs_turn_sum_deg']:.1f}° total turn",
                 aspect="equal", xlabel="Window-start forward (m)", ylabel="Window-start left (m)")
        if i == 0:
            zoom.legend(fontsize=8)
    low = np.concatenate(local_tracks).min(axis=0)-8
    high = np.concatenate(local_tracks).max(axis=0)+8
    for ax in axes[1]:
        ax.set(xlim=(low[0], high[0]), ylim=(low[1], high[1]))
    for ax in axes.flat:
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(alpha=.15)
    fig.suptitle("Frozen 150-scan windows from official KITTI reference poses", fontweight="bold")
    fig.savefig(destination, dpi=170)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scope", type=Path, required=True)
    parser.add_argument("--poses-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    plot(args.scope, args.poses_dir, args.output)
