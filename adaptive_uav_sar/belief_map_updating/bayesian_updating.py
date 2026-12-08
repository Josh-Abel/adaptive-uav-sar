"""Regional Bayesian search experiment. Run directly; edit main() to configure.
Region IDs are zero-based (row, column), with row 0 at the top of the map.
Dependencies: numpy, matplotlib. Every observation is a failed detection.
"""
from pathlib import Path
import csv
import json
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter
from matplotlib.patches import Rectangle


def normalize(belief):
    b = np.asarray(belief, dtype=float)
    if b.ndim != 2 or not np.all(np.isfinite(b)) or np.any(b < 0):
        raise ValueError('Belief must be a finite, nonnegative 2D array.')
    total = b.sum()
    if not np.isfinite(total) or total <= 0:
        raise ValueError('Belief must have positive finite mass.')
    return b / total


def gaussian_mixture_heatmap(size=101, k=3, seed=42):
    """Random reproducible Gaussian components on a unit-square grid."""
    if size < 2 or k < 1:
        raise ValueError('size >= 2 and k >= 1 required.')
    rng = np.random.default_rng(seed)
    y, x = np.mgrid[0:1:complex(0, size), 0:1:complex(0, size)]
    b = np.zeros_like(x)
    for weight in rng.dirichlet(np.ones(k)):
        cx, cy = rng.uniform(.15, .85, 2)
        sx, sy = rng.uniform(.035, .13, 2)
        component = np.exp(-.5 * (((x-cx)/sx)**2 + ((y-cy)/sy)**2))
        b += weight * component / component.sum()
    return normalize(b)


def load_sarenv_heatmap(dataset_number=1, dataset_root=None):
    root = (Path(__file__).resolve().parents[2] / 'sarenv_dataset'
            if dataset_root is None else Path(dataset_root).expanduser())
    path = root / str(dataset_number) / 'heatmap.npy'
    print(f'Loading: {path}')
    if not path.is_file():
        raise FileNotFoundError(f'{path} not found. Set dataset_root in main().')
    return np.load(path, allow_pickle=False)


def make_regions(shape, m):
    """Partition every cell exactly once, including non-divisible dimensions."""
    if not 1 <= m <= min(shape):
        raise ValueError('m must be between 1 and the smaller map dimension.')
    ys = np.linspace(0, shape[0], m+1, dtype=int)
    xs = np.linspace(0, shape[1], m+1, dtype=int)
    return {(r,c): (slice(ys[r], ys[r+1]), slice(xs[c], xs[c+1]))
            for r in range(m) for c in range(m)}


def regional_probabilities(belief, regions):
    return {region: float(belief[sl].sum()) for region, sl in regions.items()}


def bayesian_update(belief, region_slice, p_detect):
    """Condition on no detection. Scalar or full-map per-sweep detection rates.
    Returns posterior and the marginal probability of no detection.
    """
    b = normalize(belief)
    d = np.asarray(p_detect, dtype=float)
    if d.ndim != 0 and d.shape != b.shape:
        raise ValueError('p_detect must be scalar or have belief-map shape.')
    if not np.all(np.isfinite(d)) or np.any((d < 0) | (d > 1)):
        raise ValueError('p_detect must lie in [0, 1].')
    likelihood = 1 - (d if d.ndim == 0 else d[region_slice])
    b[region_slice] *= likelihood
    evidence = float(b.sum())
    if evidence <= 0:
        raise ValueError('No detection is impossible under this model; posterior undefined.')
    return b / evidence, evidence


def run_search(belief, m=4, sweeps_per_region=2, p_detect=.65,
               strategy='greedy', search_order=None, max_sweeps=12):
    """A decision selects a region, then performs sweeps_per_region passes.
    manual: visit the supplied list in order (repeated IDs allowed).
    greedy: reselect the highest-mass region after each block of sweeps.
    sequential: visit all regions in row-major order once.
    In greedy mode, search_order optionally specifies initial forced visits.
    max_sweeps caps total passes; None is allowed for finite schedules only.
    """
    b = normalize(belief)
    regions = make_regions(b.shape, m)
    if sweeps_per_region < 1 or (max_sweeps is not None and max_sweeps < 0):
        raise ValueError('Invalid sweep counts.')
    if strategy not in ('manual', 'greedy', 'sequential'):
        raise ValueError('Unknown strategy.')
    if strategy == 'greedy' and max_sweeps is None:
        raise ValueError('Greedy requires max_sweeps.')
    schedule = [tuple(r) for r in (search_order or [])]
    if strategy == 'manual' and not schedule:
        raise ValueError('Manual strategy requires search_order.')
    if strategy == 'sequential':
        schedule += [r for r in regions if r not in schedule]
    if any(r not in regions for r in schedule):
        raise ValueError('Invalid region ID in search_order.')
    history = [b.copy()]
    initial = regional_probabilities(b, regions)
    info = [{'step': 0, 'region': None, 'sweep_in_visit': 0,
             'p_no_detection': None, 'before': initial, 'after': initial}]
    print('Initial regional probabilities (percent):')
    print(np.array(list(initial.values())).reshape(m,m)*100)
    visit = 0
    while max_sweeps is None or len(history)-1 < max_sweeps:
        if visit < len(schedule):
            region = schedule[visit]
        elif strategy == 'greedy':
            region = max(regions, key=lambda r: b[regions[r]].sum())
        else:
            break
        visit += 1
        for sweep in range(1, sweeps_per_region+1):
            if max_sweeps is not None and len(history)-1 >= max_sweeps:
                break
            before = regional_probabilities(b, regions)
            b, evidence = bayesian_update(b, regions[region], p_detect)
            after = regional_probabilities(b, regions)
            step = len(history)
            history.append(b.copy())
            info.append({'step': step, 'region': region, 'sweep_in_visit': sweep,
                         'p_no_detection': evidence, 'before': before, 'after': after})
            print(f'\nSweep {step} | region {region} | pass {sweep}/{sweeps_per_region}'
                  f' | P(no detection)={evidence:.6f}')
            print('Region       Before       After      Change (pp)')
            for r in regions:
                print(f'{str(r):10s} {before[r]:10.3%} {after[r]:11.3%} '
                      f'{100*(after[r]-before[r]):+10.3f}')
    return history, info, regions


def save_results(history, info, output_dir, config=None):
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    np.save(out/'belief_history.npy', np.stack(history))
    with (out/'regional_probabilities.csv').open('w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['step','searched_row','searched_col','sweep_in_visit',
                         'p_no_detection','row','col','before','after','change'])
        for entry in info:
            searched = entry['region'] or ('','')
            for r, after in entry['after'].items():
                before = entry['before'][r]
                writer.writerow([entry['step'], *searched, entry['sweep_in_visit'],
                                 entry['p_no_detection'], *r, before, after, after-before])
    if config is not None:
        with (out/'config.json').open('w') as f:
            json.dump(config, f, indent=2, default=str)
    print(f'\nResults saved to {out.resolve()}')


def display_heatmaps(history, info, regions, interval_ms=900, save_gif=None, show=True, max_sweeps=None):
    """Animate posterior with fixed color scales, plus regional probabilities."""
    m = max(r[0] for r in regions)+1
    fig, (ax0, ax1, ax2) = plt.subplots(1,3, figsize=(15,5), layout='constrained')
    vmax = max(float(b.max()) for b in history)
    initial = ax0.imshow(history[0], cmap='inferno', vmin=0, vmax=vmax)
    current = ax1.imshow(history[0], cmap='inferno', vmin=0, vmax=vmax)
    fig.colorbar(current, ax=[ax0, ax1], shrink=.75, label='Probability per cell')
    ax0.set_title('Initial belief')
    for ax in (ax0, ax1):
        for (r,c), (ys,xs) in regions.items():
            ax.add_patch(Rectangle((xs.start-.5,ys.start-.5), xs.stop-xs.start,
                                   ys.stop-ys.start, fill=False, edgecolor='white',
                                   linewidth=.55, alpha=.6))
            ax.text(xs.start, ys.start, f'{r},{c}', color='white', fontsize=7, va='top')
        ax.set_xticks([]); ax.set_yticks([])
    highlight = Rectangle((0,0),1,1, fill=False, edgecolor='cyan', linewidth=2.5, visible=False)
    ax1.add_patch(highlight)
    regional = ax2.imshow(np.zeros((m,m)), cmap='Blues', vmin=0, vmax=1)
    ax2.set_title('Regional probability')
    ax2.set_xticks(range(m)); ax2.set_yticks(range(m))
    labels = {r: ax2.text(r[1],r[0],'',ha='center',va='center') for r in regions}
    def update(i):
        current.set_data(history[i])
        entry = info[i]
        r = entry['region']
        if max_sweeps is not None:
            ax1.set_title('Initial state' if r is None else f'Sweep {i}/{max_sweeps}: no detection in {r}')
        else:
            ax1.set_title('Initial state' if r is None else f'Sweep {i}: no detection in {r}')
        highlight.set_visible(r is not None)
        if r is not None:
            ys,xs = regions[r]
            highlight.set_bounds(xs.start-.5,ys.start-.5,xs.stop-xs.start,ys.stop-ys.start)
        masses = np.array(list(entry['after'].values())).reshape(m,m)
        regional.set_data(masses)
        for key, label in labels.items():
            val = entry['after'][key]
            label.set_text(f'{val:.1%}')
            label.set_color('white' if val > .55 else 'black')
    update(0)
    animation = FuncAnimation(fig, update, frames=len(history), interval=interval_ms,
                              repeat=True, blit=False)
    if save_gif is not None:
        animation.save(save_gif, writer=PillowWriter(fps=1000/interval_ms))
    if show:
        plt.show()
    else:
        plt.close(fig)
    return animation


def main():
    # ---- Experiment configuration ----
    map_type = 'gaussian'       # 'gaussian' or 'sarenv'
    size, k, seed = 101, 3, 42  # synthetic map only
    dataset_number = 1
    dataset_root = None        # optional absolute path to sarenv_dataset
    m = 4                      # m x m search regions
    p_detect = .65             # per-cell probability per complete sweep
    sweeps_per_region = 2      # consecutive passes before next decision
    strategy = 'greedy'        # greedy, manual, sequential
    search_order = [(0, 0)]    # manual schedule or initial forced visits
    max_sweeps = 12            # total passes, not region visits
    interval_ms = 900
    save_gif = True
    show = True
    output_dir = Path(__file__).resolve().parent / 'results'
    config = dict(map_type=map_type, size=size, k=k, seed=seed,
                  dataset_number=dataset_number, dataset_root=dataset_root,
                  m=m, p_detect=p_detect, sweeps_per_region=sweeps_per_region,
                  strategy=strategy, search_order=search_order, max_sweeps=max_sweeps)
    if map_type == 'gaussian':
        belief = gaussian_mixture_heatmap(size,k,seed)
    elif map_type == 'sarenv':
        belief = load_sarenv_heatmap(dataset_number,dataset_root)
    else:
        raise ValueError('Unknown map_type.')
    history, info, regions = run_search(belief,m,sweeps_per_region,p_detect,
                                        strategy,search_order,max_sweeps)
    save_results(history,info,output_dir,config)
    display_heatmaps(history,info,regions,interval_ms,
                     output_dir/'belief_evolution.gif' if save_gif else None,show,max_sweeps)


if __name__ == '__main__':
    main()
