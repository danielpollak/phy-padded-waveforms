"""Draw the README's step figures from one unit of a wideband sort (phy3 env).

    python docs/make_readme_figures.py KS_DIR TEMPLATE START_S [--uv 0.195]

KS_DIR is a Kilosort folder whose params.py names the raw .dat. TEMPLATE is a Kilosort
template id, START_S the start of the 2 s shown, --uv the microvolts per count.
Read-only on KS_DIR.

phy imports every .py under its plugin folders at launch, so nothing may run at import time.
"""


def main():
    import argparse
    import sys
    from pathlib import Path

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    from phy.apps.base import RawDataFilter
    from phylib.io.model import get_template_params
    from phylib.io.traces import get_ephys_reader

    HERE = Path(__file__).resolve().parent
    sys.path.insert(0, str(HERE.parent))
    from padded_waveforms import PAD_MS, filter_and_trim, read_padded

    # The one palette, shared with make_edge_figure.py: pink = 2 ms window (phy), green = 42 ms
    # window (this plugin), grey = raw data.
    RAW, PHY, GOOD, CUT = "#555555", "#c0398b", "#1f7a4d", "#f3c9a5"
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})

    ap = argparse.ArgumentParser()
    ap.add_argument("ks_dir", type=Path)
    ap.add_argument("template", type=int)
    ap.add_argument("start_s", type=float)
    ap.add_argument("--uv", type=float, default=0.195)
    a = ap.parse_args()

    p = get_template_params(a.ks_dir / "params.py")
    fs = float(p["sample_rate"])
    x = get_ephys_reader(p["dat_path"], n_channels_dat=p["n_channels_dat"], dtype=p["dtype"],
                         offset=p["offset"], sample_rate=fs)
    x = x[:, np.load(a.ks_dir / "channel_map.npy").ravel()]
    templates = np.load(a.ks_dir / "templates.npy", mmap_mode="r")
    spikes = np.load(a.ks_dir / "spike_times.npy").ravel().astype(int)
    spikes = spikes[np.load(a.ks_dir / "spike_templates.npy").ravel() == a.template]
    ch = [int(np.ptp(templates[a.template], axis=0).argmax())]
    nsw, pad = templates.shape[1], int(PAD_MS * 1e-3 * fs)
    rdf = RawDataFilter()                       # phy's own 150 Hz high-pass
    rdf.add_default_filter(fs)
    t_ms = (np.arange(nsw) - nsw // 2) / fs * 1e3
    t_pad = (np.arange(nsw + 2 * pad) - nsw // 2 - pad) / fs * 1e3

    some = np.sort(np.random.default_rng(0).choice(spikes, 100, replace=False))
    wide = read_padded(x, some, ch, nsw, pad) * a.uv
    raw = wide[:, pad:-pad, 0]
    phy = filter_and_trim(wide[:, pad:-pad], 0, rdf.apply)[..., 0]
    good = filter_and_trim(wide, pad, rdf.apply)[..., 0]
    print(f"unit {a.template}, channel {ch[0]}: left-edge SD phy {phy[:, 0].std():.0f} uV, "
          f"padded {good[:, 0].std():.0f} uV; peak-to-peak {np.ptp(good.mean(0)):.0f} uV")

    # The example spike: inside the 2 s shown, the one phy distorts most at its edges.
    i0 = int(a.start_s * fs)
    shown = spikes[(spikes > i0 + 2 * pad) & (spikes < i0 + int(2 * fs) - 2 * pad)]
    w = read_padded(x, shown, ch, nsw, pad) * a.uv
    d = np.abs(filter_and_trim(w[:, pad:-pad], 0, rdf.apply) - filter_and_trim(w, pad, rdf.apply))
    k = int(d[..., 0].max(axis=1).argmax())
    ex, ex_wide = shown[k], w[k:k + 1]
    ex_raw = ex_wide[0, pad:-pad, 0]
    ex_phy = filter_and_trim(ex_wide[:, pad:-pad], 0, rdf.apply)[0, :, 0]
    ex_all = filter_and_trim(ex_wide, 0, rdf.apply)[0, :, 0]     # filtered, not trimmed yet
    ylim = 1.1 * np.percentile(np.abs(np.r_[phy.ravel(), good.ravel()]), 99.9)

    def save(fig, name):
        fig.savefig(HERE / name, dpi=130, bbox_inches="tight")

    def overlay(ax, waves, color, title):
        ax.plot(t_ms, waves.T, c=color, lw=.5, alpha=.4)
        ax.set(title=title, xlabel="ms from spike", ylabel="µV")

    # 1. Two seconds of one channel. Black, not the branch colours, which mean a window size.
    fig, ax = plt.subplots(figsize=(10, 2.8))
    y = x[i0:i0 + int(2 * fs)][:, ch][:, 0] * a.uv
    ax.plot(np.arange(len(y)) / fs, y, c=RAW, lw=.5)
    top = y.max() + .12 * np.ptp(y)
    ax.plot((shown - i0) / fs, np.full(len(shown), top), "v", c="#999999", ms=5)
    ax.plot((ex - i0) / fs, top, "v", c="black", ms=8)
    ax.set(title="Raw recording, one channel (triangles: one unit's spikes; black: the spike below)",
           xlabel="s", ylabel="µV", xlim=(0, 2))
    save(fig, "1_wideband.png")

    # 2. Zoom, and 100 unfiltered waveforms. Each snippet minus its own median, as in the
    # pipeline figure: the offsets between spikes say nothing, the slope and curvature of the
    # slow signal under each spike do.
    fig, ax = plt.subplots(1, 2, figsize=(10, 3))
    ax[0].plot(t_pad, ex_wide[0, :, 0], c=RAW, lw=.8)
    ax[0].axvline(0, c="black", lw=.8, ls=":")
    ax[0].set(title="One spike", xlabel="ms from spike", ylabel="µV", xlim=(t_pad[0], t_pad[-1]))
    overlay(ax[1], raw - np.median(raw, axis=1, keepdims=True), RAW,
            "100 spikes of this unit, unfiltered (each centred)")
    ax[1].set(xlim=(t_ms[0], t_ms[-1]))
    fig.tight_layout()
    save(fig, "2_unfiltered.png")

    # 3. The two pipelines as a tree: one spike time, two window sizes, the same filter.
    from matplotlib.patches import ConnectionPatch
    fig = plt.figure(figsize=(10, 12.5))
    gs = fig.add_gridspec(5, 4, hspace=1.2, wspace=.5, height_ratios=[1, 1, 1, 1, 1.25])
    root = fig.add_subplot(gs[0, 1:3])
    L1, R1 = fig.add_subplot(gs[1, 0:2]), fig.add_subplot(gs[1, 2:4])
    L2, R2 = fig.add_subplot(gs[2, 0:2]), fig.add_subplot(gs[2, 2:4])
    R3 = fig.add_subplot(gs[3, 2:4])
    L4, R4 = fig.add_subplot(gs[4, 0:2]), fig.add_subplot(gs[4, 2:4], sharey=None)

    def arrow(axA, xa, axB, xb, color, label, side=1, ya=-.42, yb=1.3):
        fig.add_artist(ConnectionPatch(
            (xa, ya), (xb, yb), "axes fraction", "axes fraction", axesA=axA, axesB=axB,
            arrowstyle="-|>", mutation_scale=16, lw=1.6, color=color))
        # label beside the arrow's midpoint, in figure coordinates
        pa = fig.transFigure.inverted().transform(axA.transAxes.transform((xa, ya)))
        pb = fig.transFigure.inverted().transform(axB.transAxes.transform((xb, yb)))
        fig.text((pa[0] + pb[0]) / 2 + side * .012, (pa[1] + pb[1]) / 2, label, color=color,
                 ha="left" if side > 0 else "right", va="center", fontsize=10.5,
                 fontweight="bold")

    def short(ax, y, title, ylim=None):
        ax.plot(t_ms, y, c=PHY, lw=1.3)
        ax.set(title=title, xlabel="ms from spike", xlim=(t_ms[0], t_ms[-1]))
        if ylim is not None:
            ax.set_ylim(-ylim, ylim)

    ex_raw_wide = ex_wide[0, :, 0]
    root.plot(t_pad, ex_raw_wide, c=RAW, lw=.8)
    root.axvline(0, c="black", lw=.9, ls=":")
    root.axvspan(t_ms[0], t_ms[-1], color=PHY, alpha=.25, lw=0)
    root.axvspan(t_pad[0], t_pad[-1], ymin=.94, ymax=1, color=GOOD, alpha=.8, lw=0)
    root.set(title="The sorter gives a spike time (dotted)\npink: a 2 ms window; green bar: a 42 ms window",
             xlabel="ms from spike", ylabel="µV", xlim=(t_pad[0], t_pad[-1]))

    short(L1, ex_raw - np.median(ex_raw), "2 ms of raw data")
    L1.set_ylabel("µV")
    R1.plot(t_pad, ex_raw_wide - np.median(ex_raw_wide), c=GOOD, lw=.8)
    R1.axvspan(t_ms[0], t_ms[-1], color=GOOD, alpha=.15, lw=0)
    R1.set(title="42 ms of raw data (shaded: the same 2 ms)", xlabel="ms from spike",
           ylabel="µV", xlim=(t_pad[0], t_pad[-1]))

    short(L2, ex_phy, "Filtered: the slow slope survives", ylim)
    L2.set_ylabel("µV")
    R2.plot(t_pad, ex_all, c=GOOD, lw=.8)
    for lo, hi in ((t_pad[0], t_ms[0]), (t_ms[-1], t_pad[-1])):
        R2.axvspan(lo, hi, color=CUT, alpha=.6, lw=0)
    R2.set(title="Filtered (shaded: thrown away)",
           xlabel="ms from spike", ylabel="µV", xlim=(t_pad[0], t_pad[-1]))

    R3.plot(t_ms, ex_all[pad:-pad], c=GOOD, lw=1.3)
    R3.set(title="The middle 2 ms", xlabel="ms from spike", ylabel="µV",
           xlim=(t_ms[0], t_ms[-1]), ylim=(-ylim, ylim))

    for ax_, waves, color, name, sd in (
            (L4, phy, PHY, "2 ms window (phy's default)", phy[:, 0].std()),
            (R4, good, GOOD, "42 ms window (this plugin)", good[:, 0].std())):
        ax_.plot(t_ms, waves.T, c=color, lw=.5, alpha=.4)
        ax_.plot(t_ms, waves.mean(0), c="black", lw=1.2)
        ax_.set(title=f"Result, 100 spikes: {name}\nspread at the left edge {sd:.0f} µV (SD)",
                xlabel="ms from spike", ylabel="µV", xlim=(t_ms[0], t_ms[-1]), ylim=(-ylim, ylim))

    arrow(root, .22, L1, .5, PHY, "cut 2 ms", side=-2.5, ya=-.5)
    arrow(root, .78, R1, .5, GOOD, "cut 42 ms\n(20 ms each side)", ya=-.5, side=2.5)
    arrow(L1, .5, L2, .5, PHY, "high-pass\n150 Hz", side=-1)
    arrow(R1, .5, R2, .5, GOOD, "the same\nhigh-pass")
    arrow(R2, .5, R3, .5, GOOD, "trim to\nthe middle 2 ms")
    arrow(L2, .5, L4, .5, PHY, "nothing to trim", side=-1, yb=1.35)
    arrow(R3, .5, R4, .5, GOOD, "", yb=1.35)
    save(fig, "3_pipelines.png")


if __name__ == "__main__":
    main()
