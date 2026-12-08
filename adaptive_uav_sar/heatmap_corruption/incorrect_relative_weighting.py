"""Region-level relative weighting corruption for 2D probability maps."""
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle


def incorrect_relative_weighting(heatmap, alpha, m=4, k=2,
                                 mode="max_tv", seed=None):
    """Return corrupted map and metadata. m is regions per axis; k is top regions.

    Only positive-mass regions are eligible. Within-region conditional
    probabilities and the total selected mass are preserved (unless a
    region is assigned zero mass, in which case its conditional is undefined).
    Modes: max_tv, flip, random_extreme, random_weights.
    Alpha interpolates toward the chosen endpoint in [0, 1].
    """
    p = np.asarray(heatmap, dtype=float)
    if p.ndim != 2 or not np.isfinite(p).all() or np.any(p < 0):
        raise ValueError("Expected finite nonnegative 2D heatmap.")
    mass = float(p.sum())
    if not np.isfinite(mass) or mass <= 0:
        raise ValueError("Expected finite positive total mass.")
    if not np.isfinite(alpha) or not 0 <= alpha <= 1:
        raise ValueError("alpha must be in [0, 1].")
    if not isinstance(m, (int, np.integer)) or not 1 <= m <= min(p.shape):
        raise ValueError("m must be an integer between 1 and the smaller map dimension.")
    if not isinstance(k, (int, np.integer)) or not 2 <= k <= m*m:
        raise ValueError("k must be an integer between 2 and m*m.")
    if mode not in ("max_tv", "flip", "random_extreme", "random_weights"):
        raise ValueError("Unknown mode.")
    rng = np.random.default_rng(seed)
    # Integer edges cover all cells, including non-divisible dimensions.
    ys = np.arange(m+1, dtype=np.int64) * p.shape[0] // m
    xs = np.arange(m+1, dtype=np.int64) * p.shape[1] // m
    regions = []
    for r in range(m):
        for c in range(m):
            bounds = (int(ys[r]), int(ys[r+1]), int(xs[c]), int(xs[c+1]))
            y0,y1,x0,x1 = bounds
            M = float(p[y0:y1,x0:x1].sum())
            if M > 0:
                regions.append((M,r,c,bounds))
    if len(regions) < k:
        raise ValueError(f"Only {len(regions)} positive-mass regions; reduce k or change m.")
    # Seeded tie-breaking for equal region masses; descending order.
    order = rng.permutation(len(regions))
    chosen = sorted((regions[i] for i in order), key=lambda r: -r[0])[:k]
    masses = np.array([r[0] for r in chosen])
    selected_mass = float(masses.sum())
    w = masses / selected_mass
    target = np.zeros(k)
    if mode == "max_tv":
        target[rng.choice(np.flatnonzero(w == w.min()))] = 1
    elif mode == "flip":
        target = w[::-1].copy()
    elif mode == "random_extreme":
        target[rng.integers(k)] = 1
    else:
        target = rng.dirichlet(np.ones(k))
    new = (1-alpha)*w + alpha*target
    q = p.copy()
    if alpha != 0:
        for i, (_,r,c,(y0,y1,x0,x1)) in enumerate(chosen):
            block = p[y0:y1,x0:x1]
            q[y0:y1,x0:x1] = (block / masses[i]) * (selected_mass * new[i])
    tv = float(.5*np.abs(new-w).sum())
    endpoint_tv = float(.5*np.abs(target-w).sum())
    info = dict(alpha=float(alpha), m=int(m), k=int(k), mode=mode, seed=seed,
                original_mass=mass, final_mass=float(q.sum()), selected_mass=selected_mass,
                selected_fraction=selected_mass/mass, region_tv=tv,
                endpoint_tv=endpoint_tv, max_possible_tv=float(1-w.min()),
                whole_map_tv=float(.5*np.abs(q-p).sum()/mass),
                mass_redistributed=selected_mass*tv,
                original_weights=w.tolist(), target_weights=target.tolist(),
                corrupted_weights=new.tolist(),
                regions=[dict(rank=i+1,row=r,col=c,bounds=b,original_mass=float(masses[i]),
                              final_mass=float(selected_mass*new[i]))
                         for i,(_,r,c,b) in enumerate(chosen)],
                x_edges=xs.tolist(), y_edges=ys.tolist())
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


def display_heatmaps(original, corrupted, info, dataset=None, save_path=None, show=True):
    """Show shared/individual scales, selected regions, and weight changes."""
    fig = plt.figure(figsize=(13, 13), layout="constrained")
    gs = fig.add_gridspec(3, 2, height_ratios=[1,1,.58])
    axes = np.array([[fig.add_subplot(gs[r,c]) for c in range(2)] for r in range(2)])
    shared_max = max(float(np.max(original)), float(np.max(corrupted)))
    for r in range(2):
        for c, p in enumerate((original, corrupted)):
            ax = axes[r,c]
            im = ax.imshow(p, cmap="viridis", vmin=0,
                           vmax=shared_max if r == 0 else float(p.max()),
                           origin="upper", interpolation="nearest")
            ax.set(title=f"{'Original' if c==0 else 'Corrupted'} ({'shared' if r==0 else 'individual'} scale)",
                   xlabel="Column (x)", ylabel="Row (y)")
            for x in info['x_edges'][1:-1]:
                ax.axvline(x-.5, color='white', alpha=.35, lw=.6)
            for y in info['y_edges'][1:-1]:
                ax.axhline(y-.5, color='white', alpha=.35, lw=.6)
            for region in info['regions']:
                y0,y1,x0,x1 = region['bounds']
                ax.add_patch(Rectangle((x0-.5,y0-.5),x1-x0,y1-y0,
                                       fill=False,edgecolor='orange',linewidth=1.5))
                ax.text(x0,y0,f"R{region['rank']}",color='white',fontsize=8,
                        va='top',bbox=dict(facecolor='black',alpha=.65,pad=1))
            if r == 1:
                fig.colorbar(im, ax=ax, label="Probability mass per cell", shrink=.8)
        if r == 0:
            fig.colorbar(im, ax=axes[r], label="Probability mass per cell", shrink=.8)
    ax = fig.add_subplot(gs[2,:])
    x = np.arange(info['k'])
    for offset,key,label in [(-.25,'original_weights','Original'),(0,'corrupted_weights','Corrupted'),(.25,'target_weights','Endpoint')]:
        ax.bar(x+offset, info[key], width=.24,label=label)
    ax.set(xticks=x, xticklabels=[f"R{i+1}" for i in x], ylabel="Share of selected mass", ylim=(0,1.05))
    ax.legend(ncol=3)
    i=info
    fig.suptitle(f"Incorrect relative weighting | {dataset or 'Heatmap'} | alpha={i['alpha']:.3f} | mode={i['mode']}\n"
                 f"m={i['m']} | k={i['k']} | seed={i['seed']} | Selected mass: {i['selected_fraction']:.2%} of map\n"
                 f"Selected-region TV: {i['region_tv']:.4f} / endpoint {i['endpoint_tv']:.4f} | Whole-map TV: {i['whole_map_tv']:.4f}\n"
                 f"Mass redistributed: {i['mass_redistributed']:.6g} | Total mass: {i['original_mass']:.6g} -> {i['final_mass']:.6g}", fontsize=11)
    if save_path is not None:
        fig.savefig(save_path,dpi=160,bbox_inches='tight')
    if show:
        plt.show()
    return fig


def main():
    dataset_number = 19
    alpha = 0.75
    m = 4
    k = 2
    mode = "random_weights"  # max_tv, flip, random_extreme, random_weights
    seed = None # 42
    # heatmap = load_sarenv_heatmap(dataset_number)
    # dataset_label = f"SAREnv dataset {dataset_number}"

    # For synthetic testing, comment out the two lines above and uncomment:
    heatmap = gaussian_mixture_heatmap(size=101)
    dataset_label = "Synthetic Gaussian mixture"

    corrupted, info = incorrect_relative_weighting(heatmap, alpha, m, k, mode, seed)
    print(f"Heatmap shape: {heatmap.shape}")
    for key, value in info.items():
        print(f"{key:24s}: {value:.8g}" if isinstance(value,float) else f"{key:24s}: {value}")
    display_heatmaps(heatmap, corrupted, info, dataset=dataset_label)


if __name__ == "__main__":
    main()
