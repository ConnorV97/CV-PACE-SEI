"""Carbon K-edge strength of a spectrum (vectorised): what the algorithms steer on and what is scored."""
import numpy as np

PRE, POST = (250.0, 278.0), (283.0, 315.0)


SHORT_PRE_END = 282.0      # a short pre-edge may run a little closer to the onset (about 283 eV)


def windows(energy):
    pre = (energy >= PRE[0]) & (energy <= PRE[1])
    if np.ptp(energy[pre]) < 10.0:
        pre = (energy >= PRE[0]) & (energy <= SHORT_PRE_END)
    return pre, (energy >= POST[0]) & (energy <= POST[1])


def pooled_exponent(spec, energy_pre):
    """Power-law exponent r (background ~ E^-r) of all the given pre-edge spectra added together."""
    total = spec.sum(0)
    bins = np.array_split(np.arange(energy_pre.size), 8)
    x = np.log([energy_pre[b].mean() for b in bins])
    y = np.log([max(total[b].mean(), 1e-9) for b in bins])
    return float(np.clip(-np.polyfit(x, y, 1)[0], 0.0, 6.0))


def _post_and_background(spec, energy):
    pre, post = windows(energy)
    e_pre, y_pre = energy[pre], spec[:, pre]
    post_sum = spec[:, post].sum(1)
    if e_pre[-1] - e_pre[0] >= 10.0:                       # enough pre-edge for a power law from its two halves
        h = e_pre.size // 2
        m1, m2 = y_pre[:, :h].mean(1), y_pre[:, h:].mean(1)
        e1, e2 = e_pre[:h].mean(), e_pre[h:].mean()
        r = np.clip(np.log((np.maximum(m1, 0.0) + 1e-6) / (np.maximum(m2, 0.0) + 1e-6)) / np.log(e2 / e1), 0.0, 6.0)
        bg = (m2[:, None] * (energy[post][None, :] / e2) ** (-r[:, None])).sum(1)
    else:                                                  # short pre-edge (ID 936): one slope for all pixels,
        r = pooled_exponent(y_pre, e_pre)                  # each pixel's own pre-edge level sets the height
        ref = e_pre.mean()
        bg = y_pre.mean(1) * ((energy[post] / ref) ** (-r)).sum()
    return post_sum, bg


def net_edge(spec, energy):
    """(n, ne) spectra -> (n,) background-subtracted edge intensity."""
    post_sum, bg = _post_and_background(np.asarray(spec, float), energy)
    return post_sum - bg


def edge_snr(counts, energy, read_var=0.0):
    """Detection significance from raw electron counts."""
    post_sum, bg = _post_and_background(np.asarray(counts, float), energy)
    pre, post = windows(energy)
    n_pre, n_post = pre.sum(), post.sum()
    extra = np.asarray(read_var) * n_post * (1.0 + n_post / n_pre)    # read noise in the edge and background sums
    return (post_sum - bg) / np.sqrt(np.maximum(post_sum + bg, 0.0) + extra + 1.0)


def plot(cube="945"):
    """The carbon K-edge map this module computes, with the two energy windows it uses."""
    import demo
    import matplotlib.pyplot as plt
    from replay import Replay
    rp = Replay(cube)
    spec = rp.reference.mean(0)
    fig, ax = plt.subplots(1, 2, figsize=(11, 4), layout="constrained")
    view = (rp.energy >= 240) & (rp.energy <= 330)
    ax[0].plot(rp.energy[view], spec[view])
    for window, label in zip((PRE, POST), ("background fit", "edge")):
        ax[0].axvspan(*window, alpha=0.15 if label == "edge" else 0.07, label=label)
    ax[0].legend(frameon=False)
    ax[0].set_xlabel("energy loss (eV)")
    ax[0].set_title("mean spectrum")
    fig.colorbar(ax[1].imshow(net_edge(rp.reference, rp.energy).reshape(rp.ny, rp.nx)), ax=ax[1])
    ax[1].set_title("carbon K-edge map, cube " + cube)
    demo.save(fig, "edge_signal_" + cube)


if __name__ == "__main__":
    import sys
    plot(*sys.argv[1:2])
