"""Confidence corruption of 2D probability maps using power scaling."""
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt


def _statistics(p):
    """Statistics of the normalized spatial distribution, in cell units."""
    p = p / p.sum()
    px, py = p.sum(axis=0), p.sum(axis=1)
    x, y = np.arange(p.shape[1]), np.arange(p.shape[0])
    mx, my = float(px @ x), float(py @ y)
    vx, vy = float(px @ (x-mx)**2), float(py @ (y-my)**2)
    positive = p[p > 0]
    entropy = float(-np.sum(positive * np.log2(positive)))
    return dict(entropy=entropy, effective_cells=2.0**entropy,
                mean_x=mx, mean_y=my, variance_x=vx, variance_y=vy,
                spatial_variance=vx+vy, peak_probability=float(p.max()))


def incorrect_confidence(heatmap, alpha, valid_mask=None):
    """Return (corrupted heatmap, metadata), preserving original total mass.

    alpha in [-1, 1]; negative flattens, positive sharpens.
    Positive input support is preserved mathematically for -1 < alpha < 1
    (extreme powers can underflow). At -1, uniform over positive support,
    or over valid_mask if supplied. At +1, uniform over exact global maxima.
    A mask must contain all positive input cells. No random sampling.
    """
    p = np.asarray(heatmap, dtype=float)
    if p.ndim != 2 or not np.isfinite(p).all() or np.any(p < 0):
        raise ValueError('Expected a finite, nonnegative 2D heatmap.')
    mass = float(p.sum())
    if not np.isfinite(mass) or mass <= 0:
        raise ValueError('Heatmap must have finite positive total mass.')
    if not np.isfinite(alpha) or not -1 <= alpha <= 1:
        raise ValueError('alpha must be in [-1, 1].')
    support = p > 0
    if valid_mask is None:
        valid = support
    else:
        valid = np.asarray(valid_mask, dtype=bool)
        if valid.shape != p.shape or np.any(support & ~valid):
            raise ValueError('Mask must match heatmap shape and contain all positive cells.')
    gamma = float('inf') if alpha == 1 else (1+alpha)/(1-alpha)
    # With an explicit mask, blend towards uniform on valid cells for
    # negative alpha, continuously introducing mass at originally zero cells.
    # First apply the power transform on positive support.
    if alpha == 0:
        q = p.copy()
    elif alpha == 1:
        maxima = p == p.max()
        q = maxima.astype(float) * (mass / maxima.sum())
    elif alpha == -1:
        q = valid.astype(float) * (mass / valid.sum())
    else:
        logs = np.log(p[support])
        weights = np.exp(gamma * (logs - logs.max()))
        q = np.zeros_like(p)
        q[support] = (weights / weights.sum()) * mass
        if alpha < 0 and valid_mask is not None and np.any(valid & ~support):
            q *= 1 + alpha
            q[valid] += (-alpha) * (mass / valid.sum())
    before, after = _statistics(p), _statistics(q)
    info = dict(method=('power_scaling + uniform blend' if alpha < 0 and valid_mask is not None and np.any(valid & ~support) else 'power_scaling'), alpha=float(alpha), gamma=float(gamma),
                mask='positive support' if valid_mask is None else 'explicit valid mask',
                original_mass=mass, final_mass=float(q.sum()),
                valid_cells=int(valid.sum()),
                centroid_shift=float(np.hypot(after['mean_x']-before['mean_x'],
                                             after['mean_y']-before['mean_y'])))
    for key in before:
        info['original_'+key] = before[key]
        info['corrupted_'+key] = after[key]
    info['entropy_change'] = after['entropy'] - before['entropy']
    return q, info


def load_sarenv_heatmap(dataset_number, dataset_root=None):
    """Load SAREnv/sarenv_dataset/<number>/heatmap.npy without rescaling."""
    root = (Path(__file__).resolve().parents[2] / 'sarenv_dataset'
            if dataset_root is None else Path(dataset_root).expanduser())
    path = root / str(dataset_number) / 'heatmap.npy'
    if not path.is_file():
        raise FileNotFoundError(f'Heatmap not found: {path}')
    print(f'Loading: {path}')
    return np.load(path, allow_pickle=False)


def gaussian_mixture_heatmap(size=101):
    """Same two synthetic hotspots as spatial_displacement.py."""
    y, x = np.mgrid[0:size, 0:size] / max(size-1, 1)
    p = (np.exp(-((x-.35)**2+(y-.38)**2)/(2*.09**2)) +
         .65*np.exp(-((x-.66)**2+(y-.62)**2)/(2*.065**2)))
    p[p < .012] = 0
    return p / p.sum()



def display_heatmaps(
    original,
    corrupted,
    info,
    dataset=None,
    save_path=None,
    show=True
):
    """
    Compare original and corrupted heatmaps using both
    shared and individual color scales.

    Top row: Shared color scale.
    Bottom row: Individual color scales.
    """

    fig, axes = plt.subplots(
        2, 2,
        figsize=(13, 12),
        layout="constrained"
    )

    maps = (original, corrupted)
    titles = ("Original heatmap", "Corrupted heatmap")

    # ==========================================
    # Row 1: Shared color scale
    # ==========================================

    shared_vmax = max(
        float(np.max(original)),
        float(np.max(corrupted))
    )

    for ax, p, title in zip(axes[0], maps, titles):

        im = ax.imshow(
            p,
            cmap="viridis",
            vmin=0,
            vmax=shared_vmax,
            origin="upper",
            interpolation="nearest"
        )

        ax.set(
            title=f"{title} (shared scale)",
            xlabel="Column (x)",
            ylabel="Row (y)"
        )

    # One shared colorbar for both heatmaps
    fig.colorbar(
        im,
        ax=axes[0],
        label="Probability mass per cell",
        shrink=0.8
    )

    # ==========================================
    # Row 2: Individual color scales
    # ==========================================

    for ax, p, title in zip(axes[1], maps, titles):

        im = ax.imshow(
            p,
            cmap="viridis",
            vmin=0,
            vmax=float(np.max(p)),
            origin="upper",
            interpolation="nearest"
        )

        ax.set(
            title=f"{title} (individual scale)",
            xlabel="Column (x)",
            ylabel="Row (y)"
        )

        # Separate colorbar for each heatmap
        fig.colorbar(
            im,
            ax=ax,
            label="Probability mass per cell",
            shrink=0.8
        )

    # ==========================================
    # Experiment parameters and metrics
    # ==========================================

    i = info

    title = (
        f"Incorrect confidence | "
        f"{dataset or 'Heatmap'} | "
        f"alpha={i['alpha']:+.3f} | "
        f"gamma={i['gamma']:.4g}"
    )

    details = (
        f"Method: {i['method']} | "
        f"Mask: {i['mask']} | "
        f"Valid cells: {i['valid_cells']}\n"

        f"Entropy: "
        f"{i['original_entropy']:.4f} -> "
        f"{i['corrupted_entropy']:.4f} bits | "
        f"Change: {i['entropy_change']:+.4f} bits\n"

        f"Effective cells: "
        f"{i['original_effective_cells']:.2f} -> "
        f"{i['corrupted_effective_cells']:.2f} | "
        f"Peak probability: "
        f"{i['original_peak_probability']:.4g} -> "
        f"{i['corrupted_peak_probability']:.4g}\n"

        f"Spatial variance: "
        f"{i['original_spatial_variance']:.3f} -> "
        f"{i['corrupted_spatial_variance']:.3f} cells² | "
        f"Centroid shift: {i['centroid_shift']:.3f} cells\n"

        f"Total mass: "
        f"{i['original_mass']:.6g} -> "
        f"{i['final_mass']:.6g}"
    )

    fig.suptitle(
        title + "\n" + details,
        fontsize=10
    )

    # ==========================================
    # Save and display
    # ==========================================

    if save_path is not None:
        fig.savefig(
            save_path,
            dpi=160,
            bbox_inches="tight"
        )

    if show:
        plt.show()

    return fig



def main():
    dataset_number = 22
    alpha = 0.5
    valid_mask = None  # Default: never introduce mass at originally zero cells.
    heatmap = load_sarenv_heatmap(dataset_number)
    dataset_label = f'SAREnv dataset {dataset_number}'

    # For synthetic testing, comment out the two lines above and uncomment:
    # heatmap = gaussian_mixture_heatmap(size=101)
    # dataset_label = 'Synthetic Gaussian mixture'

    corrupted, info = incorrect_confidence(heatmap, alpha, valid_mask)
    print(f'Heatmap shape: {heatmap.shape}')
    for key, value in info.items():
        print(f'{key:30s}: {value:.8g}' if isinstance(value, float) else f'{key:30s}: {value}')
    display_heatmaps(heatmap, corrupted, info, dataset=dataset_label)


if __name__ == '__main__':
    main()
