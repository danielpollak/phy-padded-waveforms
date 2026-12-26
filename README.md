# padded_waveforms

A phy plugin that fixes waveforms that flare at the edges in wideband recordings, such as
Neuropixels 2.0.

## The problem

**1. Neuropixels 2.0 data are wideband.** Slow signals and spikes are saved in one stream.
Here are 2 s of one channel. The slow waves (here mostly 60 Hz hum) are much bigger than the
spikes.

![Two seconds of one raw channel](docs/1_wideband.png)

**2. So the waveforms have to be filtered.** Each spike rides on whatever the slow signal is
doing at that moment. Without a filter, the slow signal is still sloping or bending under each
spike. Even with each snippet centred, 100 spikes from one unit tilt different ways and spread
over about three times the spike's own size.

![One spike, and 100 unfiltered spikes](docs/2_unfiltered.png)

## Two ways to filter

The sorter gives a time for each spike. Before filtering, you choose how much data to cut
around it. Below, **pink** is always the 2 ms window and **green** the 42 ms window.

- **Pink, phy's default:** cut 2 ms, then high-pass at 150 Hz. One cycle at 150 Hz lasts
  6.7 ms, longer than the snippet, so the filter cannot tell the slow signal's slope from
  the spike, and the slope stays.
- **Green, this plugin:** cut 42 ms (20 ms on each side), apply the same filter, then keep
  only the middle 2 ms. The filter has room to remove the slow signal, and its start-up
  transient falls in the parts thrown away.

Same 100 spikes, same filter. Only the window differs, and the spread at the left edge drops
from 24 to 7 µV (SD). This unit was picked because it shows the problem clearly.

![The 2 ms and 42 ms pipelines, from one spike time to 100 waveforms](docs/3_pipelines.png)

**In other units.** One unit from each of three Neuropixels 2.0 shanks, 40 spikes each, both
pipelines on the same axes. The effect is smaller than in the unit above. Over 40 units per
shank, the median spread at the left edge drops from 17, 12 and 18 µV to 9, 8 and 8 µV.

![Three units, 2 ms window vs 42 ms window](docs/edge.png)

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
python docs/make_readme_figures.py KS_DIR TEMPLATE START_S  # figures 1-3
python docs/make_edge_figure.py docs/edge.png "NAME=KS_DIR" ...    # one unit per KS_DIR
```

## License

[MIT](LICENSE)
