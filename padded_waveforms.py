"""padded_waveforms: filter phy's waveforms with the recording around them, not alone.

phy cuts a ~2 ms snippet around each spike and then high-passes that snippet at 150 Hz. One
cycle at 150 Hz is 6.7 ms, so the filter never settles inside the snippet. On wideband data
(Neuropixels 2.0, where LFP and spikes share one stream) the waveforms flare at the edges.

This plugin reads PAD_MS more data on each side of the spike, applies phy's current filter to
that, and trims back to the original window. WaveformView changes; no data file does.

It also adds `controller.filtered_waveforms(spike_ids, channel_ids)`, which other plugins can
call. epoch_drift uses it for its per-epoch waveforms when this plugin is enabled.

Enable in ~/.phy/phy_config.py:
    c.Plugins.dirs += [r'/path/to/the/folder/holding/this/one']
    c.TemplateGUI.plugins = [..., 'PaddedWaveformsPlugin']
"""
import logging
from types import MethodType

import numpy as np

from phy import IPlugin
from phylib.utils import Bunch

logger = logging.getLogger("phy")

PAD_MS = 20.0   # extra data filtered on each side of the snippet, then discarded


def read_padded(traces, samples, channel_ids, n_samples, pad):
    """(n_spikes, n_samples + 2 * pad, n_channels) raw data, with the spike where phy puts it
    (index n_samples // 2 of the unpadded window). Past either end of the recording the edge
    sample is repeated: zeros would be a step, which is what this plugin exists to avoid."""
    dur = traces.shape[0]
    n_tot = n_samples + 2 * pad
    out = np.empty((len(samples), n_tot, len(channel_ids)), dtype=traces.dtype)
    for i, s in enumerate(samples):
        t0 = int(s) - n_samples // 2 - pad
        a, b = max(t0, 0), min(t0 + n_tot, dur)
        w = traces[a:b][:, channel_ids]
        if b - a < n_tot:
            w = np.pad(w, ((a - t0, t0 + n_tot - b), (0, 0)), mode="edge")
        out[i] = w
    return out


def filter_and_trim(data, pad, filt):
    """Centre each trace, filter along time with `filt(arr, axis=1)`, drop the padding."""
    data = data - np.median(data, axis=1, keepdims=True)
    return filt(data, axis=1)[:, pad:data.shape[1] - pad]


class PaddedWaveformsPlugin(IPlugin):
    def attach_to_controller(self, controller):
        model = controller.model
        if model.traces is None:
            logger.warning("padded_waveforms: no raw data file, so waveforms are left as phy "
                           "makes them.")
            return
        pad = int(round(PAD_MS * 1e-3 * model.sample_rate))
        nsw = model.n_samples_waveforms

        def filtered_waveforms(spike_ids, channel_ids):
            """Waveforms (n_spikes, n_samples, n_channels) under phy's current filter."""
            data = read_padded(
                model.traces, model.spike_samples[spike_ids], channel_ids, nsw, pad)
            return filter_and_trim(data, pad, controller.raw_data_filter.apply)

        controller.filtered_waveforms = filtered_waveforms

        # These two replace the controller methods of the same names. phy wraps both in its
        # on-disk cache right after plugins attach. The cache is keyed on the function and its
        # arguments, so `pad_samples` and the names below keep phy's own cached (flared)
        # waveforms, or ones made with another PAD_MS, from being shown. They are bound methods
        # because that cache tells joblib to ignore an argument called `self`.
        def padded_waveforms_with_n_spikes(
                self, cluster_id, n_spikes_waveforms, current_filter=None, pad_samples=pad):
            # The same spikes phy would pick.
            if model.spike_waveforms is not None:
                spike_ids = self.selector(
                    n_spikes_waveforms, [cluster_id],
                    subset_spikes=model.spike_waveforms.spike_ids)
            else:
                spike_ids = self.selector(
                    n_spikes_waveforms, [cluster_id], subset_chunks=True)
            channel_ids = self.get_best_channels(cluster_id)
            return Bunch(
                data=filtered_waveforms(spike_ids, channel_ids),
                channel_ids=channel_ids,
                channel_labels=self._get_channel_labels(channel_ids),
                channel_positions=model.channel_positions[channel_ids])

        def padded_mean_waveforms(self, cluster_id, current_filter=None):
            b = Bunch(self._get_waveforms(cluster_id))
            b.data = b.data.mean(axis=0)[np.newaxis]
            b.alpha = 1.
            return b
        padded_mean_waveforms.__name__ += f"_{pad}"

        controller._get_waveforms_with_n_spikes = MethodType(
            padded_waveforms_with_n_spikes, controller)
        controller._get_mean_waveforms = MethodType(padded_mean_waveforms, controller)
        logger.info("padded_waveforms: filtering waveforms with %g ms of context.", PAD_MS)
