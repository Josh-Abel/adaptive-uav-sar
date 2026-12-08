"""Spatial corruption of 2D probability heatmaps."""
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt


def _validate(heatmap, alpha):
    p = np.asarray(heatmap, dtype=float)
    if p.ndim != 2 or not np.isfinite(p).all() or np.any(p < 0):
        raise ValueError('Expected a finite, nonnegative 2D heatmap.')
    if not np.isfinite(p.sum()) or p.sum() <= 0:
        raise ValueError('Heatmap must have finite positive total mass.')
    if not 0 <= alpha <= 1:
        raise ValueError('alpha must be in [0, 1].')
    return p


def _sample_shift(dx_values, dy_values, alpha, seed):
    """Sample uniformly among shifts nearest alpha times maximum distance.

    Process one row at a time to avoid allocating full-size meshgrids.
    """
    dx_values = np.asarray(dx_values, dtype=np.int64)
    dy_values = np.asarray(dy_values, dtype=np.int64)
    d_max = float(np.hypot(np.abs(dx_values).max(), np.abs(dy_values).max()))
    target = alpha * d_max
    rng = np.random.default_rng(seed)
    best = np.inf
    count = 0
    chosen = (0, 0)
    for dy in dy_values:
        errors = np.abs(np.hypot(dx_values, dy) - target)
        local = float(errors.min())
        if local < best - 1e-10:
            best, count = local, 0
        if abs(local - best) <= 1e-10:
            indices = np.flatnonzero(np.abs(errors - best) <= 1e-10)
            n = len(indices)
            if n and rng.integers(count + n) < n:
                chosen = (int(dx_values[rng.choice(indices)]), int(dy))
            count += n
    return chosen, d_max


def _bounds(heatmap):
    """Bounding rectangle of strictly positive support, without coordinate grids."""
    ys = np.flatnonzero(np.any(heatmap > 0, axis=1))
    xs = np.flatnonzero(np.any(heatmap > 0, axis=0))
    return int(xs[0]), int(xs[-1]), int(ys[0]), int(ys[-1])


def _bounded_shift(p, dx, dy):
    h, w = p.shape
    q = np.zeros_like(p)
    x0, x1 = max(0, -dx), min(w, w - dx)
    y0, y1 = max(0, -dy), min(h, h - dy)
    if x0 < x1 and y0 < y1:
        q[y0+dy:y1+dy, x0+dx:x1+dx] = p[y0:y1, x0:x1]
    return q


def _result(p, raw, shift, d_max, alpha, mode, seed, renormalize=False):
    original_mass = float(p.sum())
    remaining = float(raw.sum())
    if renormalize and remaining <= 0:
        raise ValueError('All probability mass was cropped; cannot renormalize. Try another seed or lower alpha.')
    q = raw * (original_mass / remaining) if renormalize else raw
    dx, dy = shift
    distance = float(np.hypot(dx, dy))
    lost = max(0.0, original_mass - remaining) if mode == 'crop' else 0.0
    info = dict(mode=mode, alpha=alpha, seed=seed, renormalize=renormalize,
                dx=dx, dy=dy, displacement_distance=distance,
                max_displacement=d_max, achieved_alpha=distance/d_max if d_max else 0.0,
                original_mass=original_mass, mass_before_normalization=remaining,
                probability_mass_lost=lost, mass_lost_percent=100*lost/original_mass,
                final_mass=float(q.sum()))
    return q, info


def wrap_displacement(heatmap, alpha, seed=None):
    """Periodic shift; preserves all probability values and total mass."""
    p = _validate(heatmap, alpha)
    h, w = p.shape
    # Unique shortest signed periodic shifts (even-size half-turn counted once).
    dxs = np.arange(-((w-1)//2), w//2+1)
    dys = np.arange(-((h-1)//2), h//2+1)
    shift, d_max = _sample_shift(dxs, dys, alpha, seed)
    dx, dy = shift
    return _result(p, np.roll(p, (dy, dx), axis=(0, 1)), shift, d_max, alpha, 'wrap', seed)


def crop_displacement(heatmap, alpha, seed=None, renormalize=True):
    """Zero-filled translation, dropping out-of-grid mass.

    Uses the same half-grid distance limit as wrap mode, but allows both
    signs even on even-sized grids. Renormalization restores input mass,
    which need not equal one. Without it, total mass may become zero.
    """
    p = _validate(heatmap, alpha)
    h, w = p.shape
    shift, d_max = _sample_shift(np.arange(-(w//2), w//2+1),
                                 np.arange(-(h//2), h//2+1), alpha, seed)
    return _result(p, _bounded_shift(p, *shift), shift, d_max, alpha, 'crop', seed, renormalize)


def support_displacement(heatmap, alpha, seed=None):
    """Translate without wraparound or loss, restricting shifts to support."""
    p = _validate(heatmap, alpha)
    h, w = p.shape
    xmin, xmax, ymin, ymax = _bounds(p)
    shift, d_max = _sample_shift(np.arange(-xmin, w-xmax),
                                 np.arange(-ymin, h-ymax), alpha, seed)
    return _result(p, _bounded_shift(p, *shift), shift, d_max, alpha, 'support', seed)


def spatial_displacement(heatmap, alpha, mode='wrap', seed=None, renormalize=True):
    """Return (corrupted_heatmap, metadata). renormalize applies only to crop."""
    if mode == 'wrap':
        return wrap_displacement(heatmap, alpha, seed)
    if mode == 'crop':
        return crop_displacement(heatmap, alpha, seed, renormalize)
    if mode == 'support':
        return support_displacement(heatmap, alpha, seed)
    raise ValueError(f'Unknown mode: {mode!r}. Choose wrap, crop, or support.')


def load_sarenv_heatmap(dataset_number, dataset_root=None):
    """Load SAREnv/sarenv_dataset/<number>/heatmap.npy, without rescaling."""
    root = (Path(__file__).resolve().parents[2] / 'sarenv_dataset'
            if dataset_root is None else Path(dataset_root).expanduser())
    path = root / str(dataset_number) / 'heatmap.npy'
    if not path.is_file():
        raise FileNotFoundError(f'Heatmap not found: {path}')
    print(f'Loading: {path}')
    return np.load(path, allow_pickle=False)


def gaussian_mixture_heatmap(size=101):
    """Two synthetic hotspots with finite support and unit total mass."""
    y, x = np.mgrid[0:size, 0:size] / max(size-1, 1)
    p = (np.exp(-((x-.35)**2+(y-.38)**2)/(2*.09**2)) +
         .65*np.exp(-((x-.66)**2+(y-.62)**2)/(2*.065**2)))
    p[p < .012] = 0
    return p / p.sum()


def display_heatmaps(original, corrupted, info, dataset=None, save_path=None, show=True):
    """Compare maps using a shared color scale and display experiment metadata."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 7), layout='constrained')
    vmax = max(float(np.max(original)), float(np.max(corrupted)))
    for ax, p, title in zip(axes, (original, corrupted), ('Original heatmap', 'Corrupted heatmap')):
        im = ax.imshow(p, cmap='viridis', vmin=0, vmax=vmax, origin='upper', interpolation='nearest')
        ax.set(title=title, xlabel='Column (x)', ylabel='Row (y)')
    fig.colorbar(im, ax=axes, label='Probability mass per cell', shrink=.8)
    i = info
    title = f"Spatial displacement | {dataset or 'Heatmap'} | mode={i['mode']} | alpha={i['alpha']:.3f} | seed={i['seed']}"
    renorm = str(i['renormalize']) if i['mode'] == 'crop' else 'N/A'
    details = (f"Crop renormalization: {renorm} | dx={i['dx']:+d} | dy={i['dy']:+d} | Distance={i['displacement_distance']:.3f} cells\n"
               f"Maximum distance={i['max_displacement']:.3f} cells | Achieved alpha={i['achieved_alpha']:.4f}\n"
               f"Mass lost before normalization: {i['probability_mass_lost']:.6g} ({i['mass_lost_percent']:.3f}%)\n"
               f"Original mass={i['original_mass']:.6g} | Before normalization={i['mass_before_normalization']:.6g} | Final mass={i['final_mass']:.6g}")
    fig.suptitle(title + '\n' + details, fontsize=10)
    if save_path is not None:
        fig.savefig(save_path, dpi=160, bbox_inches='tight')
    if show:
        plt.show()
    return fig


def main():
    # Change these settings to test other displacement methods.
    dataset_number = 19
    alpha = 0.5
    mode = 'crop'  # 'wrap', 'crop', or 'support'
    seed = 42
    renormalize = True  # Only used in crop mode

    heatmap = load_sarenv_heatmap(dataset_number)
    dataset_label = f'SAREnv dataset {dataset_number}'

    # To test the synthetic Gaussian mixture instead, comment out the two
    # lines above and uncomment the following two lines:
    # heatmap = gaussian_mixture_heatmap(size=101)
    # dataset_label = 'Synthetic Gaussian mixture'

    corrupted, info = spatial_displacement(heatmap, alpha, mode, seed, renormalize)
    print(f'Heatmap shape: {heatmap.shape}')
    for key, value in info.items():
        print(f'{key:30s}: {value:.8g}' if isinstance(value, float) else f'{key:30s}: {value}')
    if info['max_displacement'] == 0:
        print('Warning: no nonzero displacement is possible in this mode.')
    display_heatmaps(heatmap, corrupted, info, dataset=dataset_label)


if __name__ == '__main__':
    main()
