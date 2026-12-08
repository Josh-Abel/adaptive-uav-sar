# Heatmap Corruption Methods

Three methods for generating incorrect initial belief maps for SAREnv search experiments. Each takes a 2D heatmap of finite, nonnegative probability masses with a positive total and returns `(corrupted, info)`: a new array of the same shape and a dictionary of experiment settings and metrics.

## Quick start

Edit the parameters in `main()` and run the desired Python file from the `heatmap_corruption` directory, e.g. `python spatial_displacement.py`.

| Shared input | Meaning |
|---|---|
| `heatmap` | Original 2D NumPy array. Total mass need not equal 1. |
| `dataset_number` | Dataset ID used by `main()` to load `sarenv_dataset/<number>/heatmap.npy`. |
| `seed` | Integer for reproducible random choices, or `None` for fresh randomness (spatial displacement and relative weighting only). |

For synthetic testing, switch to the commented-out `gaussian_mixture_heatmap(size=101)` example in `main()`. All scripts print metadata and display the original and corrupted maps.

## 1. Spatial displacement

`spatial_displacement(heatmap, alpha, mode='wrap', seed=None, renormalize=True)`

Translates the distribution horizontally and vertically to simulate a belief map that places probability in the wrong locations. The method samples a shift whose Euclidean distance is closest to `alpha * maximum_distance`.

| Mode | Behavior and output |
|---|---|
| `wrap` | Wraps mass across opposite grid edges; preserves all cell values and total mass. |
| `crop` | Shifts without wrapping, fills empty cells with zeros and discards mass outside the grid. |
| `support` | Restricts shifts to keep all positive cells inside the grid; preserves shape and mass. |

| Parameter | Meaning |
|---|---|
| `alpha` | [0, 1]: 0 = unchanged; 0.5 = approximately half the maximum shift; 1 = maximum allowed shift. |
| `mode` | Chooses the boundary handling method above. |
| `renormalize` | Crop only: `True` restores original total mass; `False` leaves cropped mass lost. |
| `seed` | Controls sampling among equally suitable shifts. |

**Reading the output:** `dx` and `dy` are signed shifts in cells (positive = right/down); `displacement_distance` is their Euclidean length. `max_displacement` is the allowed maximum and `achieved_alpha` is the actual distance divided by that maximum (zero if no shift is possible). `probability_mass_lost` and `mass_lost_percent` describe cropping before rescaling; `original_mass`, `mass_before_normalization` and `final_mass` track total mass.

**Notes:** Wrap and crop use half-grid limits along each axis; support uses the positive-cell bounding box and may allow no movement. Alpha measures translation, not centroid movement or map dissimilarity. Rectangular boundaries are enforced, not SAREnv's circular search mask. Crop raises an error if renormalization is requested after all mass is lost.

## 2. Incorrect confidence

`incorrect_confidence(heatmap, alpha, valid_mask=None)`

Sharpens or flattens cell probabilities using power scaling, with exponent `gamma = (1 + alpha) / (1 - alpha)` for interior alpha values. Total mass is preserved; no explicit spatial translation is applied. There is no selectable mode or random seed.

| Alpha | Behavior and output |
|---|---|
| -1 | Uniform mass over positive input cells, or over the supplied valid mask. |
| -1 < alpha < 0 | Lower confidence: probabilities become more similar. |
| 0 | Original heatmap unchanged. |
| 0 < alpha < 1 | Higher confidence: large probabilities become relatively larger. |
| 1 | All mass is shared equally among cells tied for the original global maximum. |

| Parameter | Meaning |
|---|---|
| `alpha` | [-1, 1]: controls sharpening or flattening, not a linear percentage change in entropy or variance. |
| `valid_mask` | Optional boolean-like array of the same shape containing all positive input cells. With negative alpha, additional valid zero cells can receive mass through a uniform blend. Default: preserve original positive support (apart from numerical underflow or the +1 endpoint). |

**Reading the output:** `gamma` is the power exponent (infinity at +1). Entropy (bits) measures concentration: lower means more concentrated. Effective cells (`2**entropy`) express the equivalent number of equally probable cells. Peak probability is the maximum normalized cell probability. Spatial variance (cells²) measures spread around the centroid; centroid shift (cells) measures movement of the weighted mean. Compare original and corrupted metrics and check that total mass is preserved.

**Notes:** Multiple hotspots can change relative importance, so centroid and spatial variance need not remain fixed or vary monotonically. Uniform maps on their unchanged support stay uniform.

## 3. Incorrect relative weighting

`incorrect_relative_weighting(heatmap, alpha, m=4, k=2, mode='max_tv', seed=None)`

Partitions the map into `m × m` regions, selects the `k` regions with the highest positive mass, and redistributes their combined mass. Each selected region is rescaled uniformly, preserving its internal relative probabilities while its mass remains positive. Unselected regions and total mass remain unchanged.

| Mode | Target weights at alpha = 1 |
|---|---|
| `max_tv` | Transfers all selected mass to the originally smallest selected region, maximizing total variation (TV). |
| `flip` | Reverses the original ranked weights among the selected regions. |
| `random_extreme` | Transfers all selected mass to one randomly chosen selected region. |
| `random_weights` | Samples new relative weights from a uniform Dirichlet distribution. |

| Parameter | Meaning |
|---|---|
| `alpha` | [0, 1]: 0 = unchanged; 0.5 = halfway to target weights; 1 = target weights. Interpolation is linear. |
| `m` | Number of regions per axis (e.g. 4 gives 16 regions). Must not exceed the smaller map dimension. |
| `k` | Number of highest-mass regions selected; 2 to m², with at least k positive-mass regions required. |
| `mode` | Chooses the target weighting strategy above. |
| `seed` | Controls random targets and tie-breaking. Keep it fixed when comparing alpha values. |

**Reading the output:** `original_weights`, `corrupted_weights` and `target_weights` are shares of selected mass, each summing to 1. `selected_fraction` is the share of the whole map covered by the selected regions. `region_tv` is the fraction of selected mass redistributed; it equals alpha times `endpoint_tv`. `max_possible_tv` is the theoretical maximum for those regions. `whole_map_tv` is the fraction of the entire map redistributed; `mass_redistributed` is the absolute mass moved. `regions` identifies selected grid blocks and their original/final masses.

Example: weights (0.4, 0.6), `max_tv`, alpha = 0.5 produce (0.7, 0.3), redistributing 30% of selected mass.

**Notes:** Alpha is relative to the chosen endpoint, which is maximally different only in `max_tv` mode. Grid boundaries can split a hotspot; zero-weight regions disappear entirely. A small selected fraction limits whole-map corruption.

## Reading the plots and helper functions

| Display | Interpretation |
|---|---|
| Shared color scale | Compare absolute cell masses directly between maps. |
| Individual color scales (where enabled) | Compare spatial patterns even when peak magnitudes differ; colors alone do not imply equal masses. |
| Relative weighting overlays and bars | Orange outlines mark selected regions; bars compare original, corrupted and target weights. |

`display_heatmaps(original, corrupted, info, dataset=None, save_path=None, show=True)` returns a Matplotlib figure. `dataset` labels it, `save_path` optionally saves it, and `show=False` suppresses interactive display. `load_sarenv_heatmap(dataset_number, dataset_root=None)` loads without renormalizing; `dataset_root` optionally overrides the dataset directory. `gaussian_mixture_heatmap(size=101)` creates a normalized square map with two truncated Gaussian hotspots.

**Experiment tip:** Alpha is method-specific. The same alpha across methods does not imply equal whole-map corruption. Record the returned metrics alongside alpha when comparing experiments.
