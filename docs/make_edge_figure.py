"""Draw docs/edge.png: the 2 ms and 42 ms pipelines side by side, one unit per recording.

    python docs/make_edge_figure.py OUT.png "NAME=KS_DIR" ["NAME=KS_DIR" ...]

Each raw file is KS_DIR/../continuous.dat (int16, 384 channels). "With context" is an
independent check on the plugin: scipy's sosfiltfilt on the spike plus 20 ms each side.
Counts are converted at 0.195 uV, the bit_volts Open Ephys writes for NP1.0 and NP2.0 alike.
Colours match make_readme_figures.py: pink = 2 ms window, green = 42 ms window.
Read-only on the recordings.

phy imports every .py under its plugin folders at launch, so nothing may run at import time.
"""


def main():
    import sys
    from pathlib import Path

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    from scipy.signal import butter, lfilter, sosfiltfilt

    FS, N_CH, PAD = 30000., 384, 600
    b, a = butter(3, 150 / FS * 2, "high")
    sos = butter(3, 150 / FS * 2, "high", output="sos")

    def phy_filter(x):
        x = lfilter(b, a, x, axis=1)[:, ::-1]
        return lfilter(b, a, x, axis=1)[:, ::-1]

    PHY, GOOD, UV = "#c0398b", "#1f7a4d", 0.195
    plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False})
    rng = np.random.default_rng(0)
    sessions = [s.split("=", 1) for s in sys.argv[2:]]
    fig, ax = plt.subplots(1, len(sessions), figsize=(3.6 * len(sessions), 3), squeeze=False)
    ax = ax[0]
    for i, (name, ks) in enumerate(sessions):
        ks = Path(ks)
        d = np.memmap(ks.parent / "continuous.dat", np.int16, "r").reshape(-1, N_CH)
        times = np.load(ks / "spike_times.npy").ravel().astype(int)
        unit = np.load(ks / "spike_templates.npy").ravel()
        templates = np.load(ks / "templates.npy")
        cmap = np.load(ks / "channel_map.npy").ravel()
        n = templates.shape[1]
        h = n // 2
        ids, counts = np.unique(unit, return_counts=True)
        ids = ids[counts > 300]
        units = []
        for u in rng.choice(ids, min(40, len(ids)), False):
            t = times[unit == u]
            t = t[(t > PAD + h) & (t < len(d) - PAD - n)]
            t = np.sort(rng.choice(t, 40, False))
            ch = cmap[np.ptp(templates[u], axis=0).argmax()]
            w = np.stack([d[s - h - PAD:s - h + n + PAD, ch] for s in t]).astype(float) * UV
            snip = w[:, PAD:PAD + n]
            units.append((u, phy_filter(snip - np.median(snip, axis=1, keepdims=True)),
                          sosfiltfilt(sos, w - w.mean(1, keepdims=True), axis=1)[:, PAD:PAD + n]))
        sd = [np.median([e[j][:, 0].std() for e in units]) for j in (1, 2)]
        print(f"{name}: left-edge SD across spikes (uV), phy {sd[0]:.0f}, context {sd[1]:.0f}")
        units.sort(key=lambda e: -np.ptp(e[2].mean(0)))
        # One axes per recording: the 2 ms pipeline on the left, the 42 ms one on the right, on
        # the same y scale, so a pair is always one unit.
        t_ms = (np.arange(n) - h) / FS * 1e3
        gap = t_ms[-1] - t_ms[0] + .6
        # The unit at the first quartile of size: clear, but not the biggest.
        u, short, wide = units[len(units) // 4]
        x = ax[i]
        for off, waves, c in ((0, short, PHY), (gap, wide, GOOD)):
            x.plot(t_ms + off, waves.T, c=c, lw=.4, alpha=.5)
            x.plot(t_ms + off, waves.mean(0), c="black", lw=1)
        m = 1.1 * np.percentile(np.abs(np.r_[short.ravel(), wide.ravel()]), 99.5)  # not an outlier
        x.set_ylim(-m, m)
        x.set_xticks(np.r_[-1, 0, 1, gap - 1, gap, gap + 1], ["-1", "0", "1"] * 2)
        if i == 0:
            x.set_ylabel("µV")
        x.set_xlabel("ms from spike")
        print(f"  shown: unit {u}")
    fig.legend(handles=[plt.Line2D([], [], c=PHY, lw=2), plt.Line2D([], [], c=GOOD, lw=2)],
               labels=["cut 2 ms, filter (phy's default)",
                       "cut 42 ms, filter, keep the middle 2 ms (this plugin)"],
               loc="upper center", ncol=2, frameon=False, bbox_to_anchor=(.5, 1.0))
    fig.tight_layout(rect=(0, 0, 1, .9))
    plt.savefig(sys.argv[1], dpi=110)


if __name__ == "__main__":
    main()
