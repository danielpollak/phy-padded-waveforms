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

    # 1. Two seconds of one channel
    fig, ax = plt.subplots(figsize=(10, 2.8))
    y = x[i0:i0 + int(2 * fs)][:, ch][:, 0] * a.uv
    ax.plot(np.arange(len(y)) / fs, y, c=RAW, lw=.5)
    top = y.max() + .12 * np.ptp(y)
    ax.plot((shown - i0) / fs, np.full(len(shown), top), "v", c=GOOD, ms=5)
    ax.plot((ex - i0) / fs, top, "v", c=PHY, ms=8)
    ax.set(title="Raw recording, one channel (triangles: one unit's spikes; pink: the spike below)",
           xlabel="s", ylabel="µV", xlim=(0, 2))
    save(fig, "1_wideband.png")

    # 2. Zoom, and 100 unfiltered waveforms
    fig, ax = plt.subplots(1, 2, figsize=(10, 3))
    ax[0].plot(t_pad, ex_wide[0, :, 0], c=RAW, lw=.8)
    ax[0].axvspan(t_ms[0], t_ms[-1], color=PHY, alpha=.2, lw=0)
    ax[0].set(title="One spike (shaded: the 2 ms phy cuts out)", xlabel="ms from spike", ylabel="µV",
              xlim=(t_pad[0], t_pad[-1]))
    overlay(ax[1], raw, RAW, "100 spikes of this unit, unfiltered")
    fig.tight_layout()
    save(fig, "2_unfiltered.png")

    # 3. phy's default
    fig, ax = plt.subplots(1, 3, figsize=(10, 3))
    ax[0].plot(t_ms, ex_raw - np.median(ex_raw), c=RAW)
    ax[0].set(title="Cut 2 ms", xlabel="ms from spike", ylabel="µV", ylim=(-ylim, ylim))
    ax[1].plot(t_ms, ex_phy, c=PHY)
    ax[1].set(title="Then filter it", xlabel="ms from spike", ylim=(-ylim, ylim))
    overlay(ax[2], phy, PHY, "100 spikes, phy's default")
    ax[2].set(ylim=(-ylim, ylim), ylabel="")
    fig.tight_layout()
    save(fig, "3_phy_default.png")

    # 4. This plugin
    fig, ax = plt.subplots(1, 3, figsize=(10, 3), gridspec_kw={"width_ratios": [1.6, 1, 1]})
    ax[0].plot(t_pad, ex_all, c=GOOD, lw=.8)
    for lo, hi in ((t_pad[0], t_ms[0]), (t_ms[-1], t_pad[-1])):
        ax[0].axvspan(lo, hi, color=CUT, alpha=.6, lw=0)
    ax[0].set(title="Cut 42 ms, filter it (shaded: discarded)", xlabel="ms from spike", ylabel="µV",
              xlim=(t_pad[0], t_pad[-1]))
    ax[1].plot(t_ms, ex_all[pad:-pad], c=GOOD)
    ax[1].set(title="Keep the middle 2 ms", xlabel="ms from spike", ylim=(-ylim, ylim))
    overlay(ax[2], good, GOOD, "100 spikes, this plugin")
    ax[2].set(ylim=(-ylim, ylim), ylabel="")
    fig.tight_layout()
    save(fig, "4_padded.png")


if __name__ == "__main__":
    main()
