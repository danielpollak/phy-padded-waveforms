"""Draw docs/edge.png: phy's filtering vs filtering with context, two units per recording.

    python docs/make_edge_figure.py OUT.png "NAME=KS_DIR" ["NAME=KS_DIR" ...]

Each raw file is KS_DIR/../continuous.dat (int16, 384 channels). "With context" is an
independent check on the plugin: scipy's sosfiltfilt on the spike plus 20 ms each side.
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

    rng = np.random.default_rng(0)
    sessions = [s.split("=", 1) for s in sys.argv[2:]]
    fig, ax = plt.subplots(len(sessions), 4, figsize=(11, 2.6 * len(sessions)), squeeze=False)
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
            w = np.stack([d[s - h - PAD:s - h + n + PAD, ch] for s in t]).astype(float)
            snip = w[:, PAD:PAD + n]
            units.append((u, phy_filter(snip - np.median(snip, axis=1, keepdims=True)),
                          sosfiltfilt(sos, w - w.mean(1, keepdims=True), axis=1)[:, PAD:PAD + n]))
        sd = [np.median([e[j][:, 0].std() for e in units]) for j in (1, 2)]
        print(f"{name}: left-edge SD across spikes (counts), phy {sd[0]:.0f}, context {sd[1]:.0f}")
        units.sort(key=lambda e: -np.ptp(e[2].mean(0)))
        for j, k in enumerate((len(units) // 4, len(units) // 2)):
            u, *waves = units[k]
            m = np.abs(waves[0]).max()
            for q, label in enumerate(("phy: snippet only", "same spikes, with context")):
                x = ax[i][2 * j + q]
                x.plot(waves[q].T, c="#c060b0", lw=.4, alpha=.6)
                x.set_ylim(-m, m)
                x.set_title(f"{name} u{u}\n{label}", fontsize=8)
    plt.tight_layout()
    plt.savefig(sys.argv[1], dpi=90)


if __name__ == "__main__":
    main()
