"""Unit tests (phy3 env): python -m pytest tests"""
import sys
from pathlib import Path

import numpy as np
from phy.apps.base import RawDataFilter
from phylib.io.traces import extract_waveforms

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from padded_waveforms import PAD_MS, filter_and_trim, read_padded  # noqa: E402

FS = 30000.
NSW = 61
PAD = int(PAD_MS * 1e-3 * FS)


def _recording(seconds=2, seed=0):
    """Noise (SD 10) on a large 8 Hz wave, one offset per channel: a stand-in for wideband."""
    rng = np.random.default_rng(seed)
    t = np.arange(int(seconds * FS)) / FS
    lfp = 2000 * np.sin(2 * np.pi * 8 * t)[:, None] + np.arange(4) * 50
    return (lfp + rng.normal(0, 10, (len(t), 4))).astype(np.int16)


def _filter():
    f = RawDataFilter()
    f.add_default_filter(FS)
    return f.apply


def test_window_matches_phys_own():
    x = _recording()
    s, ch = np.array([5000, 20001, 40000]), np.array([2, 0])
    for nsw in (61, 82):
        ref = extract_waveforms(x, s, ch, n_samples_waveforms=nsw)
        got = read_padded(x, s, ch, nsw, PAD)
        assert np.array_equal(got[:, PAD:-PAD], ref)
        assert np.array_equal(read_padded(x, s, ch, nsw, 0), ref)


def test_recording_ends_repeat_the_edge_sample():
    x = _recording()
    w = read_padded(x, [10, len(x) - 5], [1], NSW, PAD)
    assert w.shape == (2, NSW + 2 * PAD, 1)
    assert (w[0, :PAD + NSW // 2 - 10] == x[0, 1]).all()
    assert (w[1, -10:] == x[-1, 1]).all()


def test_matches_filtering_the_whole_recording_and_phy_does_not():
    x, ch, filt = _recording(), np.arange(4), _filter()
    s = np.random.default_rng(1).integers(2000, len(x) - 2000, 100)
    whole = filt(x - np.median(x, axis=0), axis=0)
    ref = np.stack([whole[i - NSW // 2:i - NSW // 2 + NSW] for i in s])
    err = np.abs(filter_and_trim(read_padded(x, s, ch, NSW, PAD), PAD, filt) - ref).max()
    phy_err = np.abs(filter_and_trim(read_padded(x, s, ch, NSW, 0), 0, filt) - ref).max()
    assert err < 1 < 50 < phy_err, (err, phy_err)


def test_raw_filter_only_centres():
    x = _recording()
    raw = filter_and_trim(read_padded(x, [9000], [0], NSW, PAD), PAD, lambda a, axis=None: a)
    d = raw[0, :, 0] - x[9000 - NSW // 2:9000 - NSW // 2 + NSW, 0]
    assert np.allclose(d, d[0])
