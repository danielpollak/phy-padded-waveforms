"""GUI check for padded_waveforms on a COPY of a sort (phy3 env). Opens a phy window.

    python tests/gui_check.py COPY_OF_KILOSORT_DIR OUT_DIR

Opens the sort without the plugin and then with it, so the second run would pick up phy's own
cached waveforms if the plugin let it. Compares the edge spread (SD across spikes) of the same
clusters, saves a screenshot of WaveformView each time, and closes without saving. Point it at
a copy: phy writes its .phy cache into the sort folder.
"""
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
from phy.apps.template import TemplateController
from phy.cluster.views import WaveformView
from phy.gui.qt import QApplication, create_app
from phylib.io.model import load_model

PLUGINS = Path(__file__).resolve().parents[2]
ks, out = Path(sys.argv[1]), Path(sys.argv[2])
create_app()
app = QApplication.instance()


def pump(seconds):
    end = time.time() + seconds
    while time.time() < end:
        app.processEvents()


def run(name, plugins, cids=None):
    c = TemplateController(
        model=load_model(ks / "params.py"), dir_path=ks, plugins=plugins,
        plugin_dirs=[str(PLUGINS)] if plugins else [],
        config_dir=Path(tempfile.mkdtemp()))          # leaves ~/.phy alone
    assert c.attached_plugins == plugins
    gui = c.create_gui()
    gui.show()
    end = time.time() + 120
    while not c.supervisor.cluster_view.is_ready() and time.time() < end:
        app.processEvents()
    spc = c.supervisor.clustering.spikes_per_cluster
    if cids is None:
        cids = sorted((k for k in spc if len(spc[k]) > 500), key=lambda k: -len(spc[k]))[::10][:12]
    data, dt = [], []
    for cid in cids:
        t = time.perf_counter()
        b = c._get_waveforms(cid)
        dt.append(time.perf_counter() - t)
        data.append(b.data[..., 0])
        mean = c._get_mean_waveforms(cid).data
        assert np.allclose(mean[0], b.data.mean(axis=0))
    c.supervisor.select([cids[0]])
    pump(6)
    view = next(v for v in gui.views if isinstance(v, WaveformView))
    view.canvas.update()
    pump(1)
    view.canvas.grabFramebuffer().save(str(out / f"{name}.png"))
    ev = getattr(c, "epoch_drift", None)
    epochs = None
    if ev is not None:
        t = time.perf_counter()
        epochs = [ev.epoch_waveforms(cid) for cid in cids]
        print(f"{name}: epoch_drift {1e3 * (time.perf_counter() - t) / len(cids):.0f} ms/unit")
    # phy's raw filter still works through the plugin
    c.raw_data_filter.set("raw")
    raw = c._get_waveforms(cids[0]).data[..., 0]
    c.raw_data_filter.set("high_pass")
    assert not np.allclose(raw, data[0])
    gui.close()
    pump(1)
    print(f"{name}: {1e3 * np.median(dt):.0f} ms/unit for WaveformView")
    return cids, data, epochs


def edge(data):
    return np.median([d[:, 0].std() for d in data])


def epoch_edge(epochs):
    return np.median([b.spikes[:, 0, 0].std() for e in epochs for b in e.epochs
                      if b.spikes is not None])


cids, phy, ep0 = run("phy", ["EpochDriftPlugin"])
_, padded, ep1 = run("padded", ["EpochDriftPlugin", "PaddedWaveformsPlugin"], cids)
assert [d.shape for d in phy] == [d.shape for d in padded]
print(f"left-edge SD across spikes: WaveformView {edge(phy):.0f} -> {edge(padded):.0f}, "
      f"epoch_drift {epoch_edge(ep0):.0f} -> {epoch_edge(ep1):.0f}")
assert edge(padded) < edge(phy) and epoch_edge(ep1) < epoch_edge(ep0)
print("ok")
