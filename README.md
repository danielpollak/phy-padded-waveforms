# padded_waveforms

A phy plugin that fixes waveforms that flare at the edges in wideband recordings, such as
Neuropixels 2.0.

## The problem

**1. Neuropixels 2.0 data are wideband.** Slow signals and spikes are saved in one stream.
Here are 2 s of one channel. The slow waves (here mostly 60 Hz hum) are much bigger than the
spikes.

![Two seconds of one raw channel](docs/1_wideband.png)

**2. So the waveforms have to be filtered.** Each spike rides on whatever the slow signal is
doing at that moment. Without a filter, 100 spikes from one unit are scattered over about
2000 µV, and the spike is barely visible.

![One spike, and 100 unfiltered spikes](docs/2_unfiltered.png)

**3. By default, phy cuts first and filters second.** It cuts out about 2 ms around each
spike, then high-passes that snippet at 150 Hz. One cycle at 150 Hz lasts 6.7 ms, so the
filter never settles: its start-up transient (ringing) covers the snippet. The slow signal
is different under every spike, so the traces fan out at the edges.

![Phy's default: cut 2 ms, then filter](docs/3_phy_default.png)

## The fix

**4. Cut wide, filter, then trim.** This plugin takes an extra 20 ms on each side, runs the
same filter, and throws the extra away. The transient (far left) goes with it.

![This plugin: cut 42 ms, filter, keep the middle 2 ms](docs/4_padded.png)

These are the same 100 spikes and the same filter as in step 3. The spread at the left edge
drops from 24 to 7 µV (SD). This unit was picked because it shows the problem clearly.

**Across recordings.** The first four rows are Neuropixels 2.0. The last is Neuropixels 1.0,
whose spike band is already high-passed in hardware, so phy's default is fine there.

![Phy's default vs filtering with context, five recordings](docs/edge.png)

## Install

Clone this repo into a folder of plugins, then add to `~/.phy/phy_config.py`:

```python
c.Plugins.dirs += [r'C:\path\to\that\folder']
c.TemplateGUI.plugins = ['PaddedWaveformsPlugin']
```

Restart phy. There is nothing to click. It was tested with phy 2.0b6 and needs the raw data
file.

## Good to know

- **Display only.** Your data, spike times and cluster labels are untouched. Spike sorters
  such as Kilosort filter the continuous recording, so they don't have this problem.
- **Speed.** The first view of a unit takes about 0.2 s instead of 0.02 s (100 spikes, from an
  SSD). After that phy's cache makes it instant.
- **phy's filter switch (alt+r) still works.**
- **Other plugins** can call `controller.filtered_waveforms(spike_ids, channel_ids)`.
- **Not covered:** the "raw" amplitude type in AmplitudeView still uses phy's own filtering.
- **The padding** is `PAD_MS` in `padded_waveforms.py`. In four recordings, 20 ms matched
  filtering with 100 ms of padding to within 0.2 counts. 10 ms was off by up to 9.

## Tests and figures

```bash
python -m pytest tests
python tests/gui_check.py COPY_OF_KILOSORT_DIR OUT_DIR      # opens a phy window
python docs/make_readme_figures.py KS_DIR TEMPLATE START_S  # figures 1-4
python docs/make_edge_figure.py docs/edge.png "NAME=KS_DIR" ...
```

## License

[MIT](LICENSE)
