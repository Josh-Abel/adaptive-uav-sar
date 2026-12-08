# Phase 3: Detection Model and Probability Support

Game Plan 2 | SAR research

## 1. Detection model and assumptions

- One UAV searches for one stationary target on a discrete grid.
- The initial detection footprint consists of exactly one cell: the UAV's current cell.
- The sensor has a configurable probability of detection, $P_D \in [0,1]$, conditional on the target being in that cell.
- A successful detection terminates the search. A failed detection triggers a sequential Bayesian update for adaptive strategies. Fixed-prior strategies retain their initial map.
- Assume no false positives and conditionally independent detection attempts given the target location and search actions.
- Invalid cells (outside the valid search mask) always have zero probability. Valid cells may also have zero probability, but remain physically eligible for search.

Let $V$ be the set of valid cells, $X$ the true target location, $c_t$ the observed cell, and $b_t(x)$ the belief before observation $t+1$. The initial belief satisfies $\sum_{x\in V} b_0(x)=1$. The target is sampled from a separate ground-truth distribution, not necessarily the UAV's initial belief.

### 1.1 Observation likelihood

For a failed detection, denoted $o_{t+1}=0$:

$$
P(o_{t+1}=0\mid X=x,c_t)=
\begin{cases}
1-P_D, & x=c_t,\\
1, & x\ne c_t.
\end{cases}
$$

Only the observed cell receives direct negative evidence. The relative probabilities of the other cells remain unchanged, although their normalized probabilities generally increase.

## 2. Sequential Bayesian updating

Bayes' theorem gives

$$
b_{t+1}(x)=\frac{b_t(x)P(o_{t+1}=0\mid X=x,c_t)}{Z_t},
$$

where the normalization denominator is

$$
\begin{aligned}
Z_t &= \sum_{x\in V} b_t(x)P(o_{t+1}=0\mid X=x,c_t)\\
&= b_t(c_t)(1-P_D)+\sum_{x\in V,\,x\ne c_t} b_t(x)\\
&= b_t(c_t)(1-P_D)+1-b_t(c_t)\\
&= 1-b_t(c_t)P_D.
\end{aligned}
$$

Therefore,

$$
b_{t+1}(x)=
\begin{cases}
\dfrac{b_t(c_t)(1-P_D)}{1-b_t(c_t)P_D}, & x=c_t,\\[6pt]
\dfrac{b_t(x)}{1-b_t(c_t)P_D}, & x\ne c_t.
\end{cases}
$$

The denominator costs $O(1)$ to calculate, but explicitly dividing the entire map by it costs $O(M)$, where $M$ is the number of grid cells ($M=N^2$ for an $N\times N$ map). NumPy vectorization reduces the overhead of this division but does not change its complexity.

## 3. Efficient updating with unnormalized weights

### 3.1 Representation (lazy normalization)

Instead of storing normalized probabilities after every observation, maintain unnormalized weights $w_t(x)$ and their running sum $S_t$:

$$
S_t=\sum_{x\in V}w_t(x),\qquad b_t(x)=\frac{w_t(x)}{S_t}.
$$

Initialize $w_0(x)=b_0(x)$ and $S_0=1$. After a failed detection, multiply only the observed cell's weight by its observation likelihood:

$$
w_{t+1}(x)=\begin{cases}
w_t(c_t)(1-P_D), & x=c_t,\\
w_t(x), & x\ne c_t.
\end{cases}
$$

### 3.2 Deriving the running-sum update

Since only one stored weight changes, we can subtract its old value from the previous sum and add its new value:

$$
\begin{aligned}
S_{t+1}&=S_t-w_t(c_t)+w_{t+1}(c_t)\\
&=S_t-w_t(c_t)+w_t(c_t)(1-P_D)\\
&=S_t-w_t(c_t)+w_t(c_t)-w_t(c_t)P_D\\
&=S_t-w_t(c_t)P_D.
\end{aligned}
$$

Thus,

$$
\boxed{S_{t+1}=S_t-w_t(c_t)P_D.}
$$

Intuitively, $w_t(c_t)P_D$ is exactly the weight removed from the observed cell. Because all other stored weights remain unchanged, it is also exactly the amount removed from the total sum.

### 3.3 Why this is equivalent to standard Bayes

Substitute $b_t(c_t)=w_t(c_t)/S_t$ into the standard denominator:

$$
\begin{aligned}
Z_t&=1-b_t(c_t)P_D\\
&=1-\frac{w_t(c_t)P_D}{S_t}\\
&=\frac{S_t-w_t(c_t)P_D}{S_t}\\
&=\frac{S_{t+1}}{S_t}.
\end{aligned}
$$

Writing $L_t(x)=P(o_{t+1}=0\mid X=x,c_t)$, the Bayesian update becomes

$$
\begin{aligned}
b_{t+1}(x)&=\frac{b_t(x)L_t(x)}{Z_t}\\
&=\frac{[w_t(x)/S_t]L_t(x)}{S_{t+1}/S_t}\\
&=\frac{w_t(x)L_t(x)}{S_{t+1}}\\
&=\frac{w_{t+1}(x)}{S_{t+1}}.
\end{aligned}
$$

The two approaches produce the same posterior in exact arithmetic. Note that $S_{t+1}$ is the cumulative unnormalized mass, whereas $Z_t$ is the normalization factor for the current observation only. They are generally not equal.

### 3.4 Numerical example

Start with the following normalized map and observe the center cell of the bottom row twice, with $P_D=0.8$:

$$
w_0=b_0=\begin{bmatrix}0.10&0.20&0.10\\0.15&0.30&0.15\end{bmatrix},\qquad S_0=1.
$$

| Quantity | Initial | First failure | Second failure |
|---|---:|---:|---:|
| Observed cell weight | 0.30 | 0.06 | 0.012 |
| Weight removed | - | 0.24 | 0.048 |
| Running sum | 1.00 | 0.76 | 0.712 |
| Observed cell probability | 0.30 | 0.078947 | 0.016854 |
| Probability of the unchanged 0.20 cell | 0.20 | 0.263158 | 0.280899 |

For the first failure, $S_1=1-0.30(0.8)=0.76$. For the second, $S_2=0.76-0.06(0.8)=0.712$. Only one stored weight changes each time, but dividing by the new running sum implicitly updates every probability.

### 3.5 Regional probability caching

For each disjoint region $R_i$, maintain its unnormalized mass:

$$
W_t(R_i)=\sum_{x\in R_i\cap V}w_t(x).
$$

If the observed cell belongs to region $R_j$, update its cached mass by the same amount removed from the global sum:

$$
W_{t+1}(R_j)=W_t(R_j)-w_t(c_t)P_D.
$$

All other regional weights remain unchanged. The normalized regional probability is $B_t(R_i)=W_t(R_i)/S_t$. Since all regions share the same positive denominator,

$$
\arg\max_i B_t(R_i)=\arg\max_i W_t(R_i).
$$

Thus, the adaptive ranked-region strategy can select its next region after each complete sweep without generating the normalized map. This does not change the agreed tie-breaking rules or revisit policies. Selecting the maximum by scanning $K$ regions costs $O(K)$, even though updating the observed cell, region and global sum costs $O(1)$.

### 3.6 Implementation and complexity

```python
# Initialize once after preprocessing (float64 NumPy array).
weights = belief_map.copy()
total_mass = weights.sum()
# region_mass and region_id are initialized from the region partition.

# After each failed detection at a valid cell (y, x):
removed = weights[y, x] * P_D
weights[y, x] *= 1 - P_D
total_mass -= removed
region_mass[region_id[y, x]] -= removed

# Normalize only when required, after checking total_mass > 0.
cell_probability = weights[y, x] / total_mass
normalized_map = weights / total_mass
```

| Operation | Explicit NumPy normalization | Lazy normalization |
|---|---:|---:|
| Single-cell denominator | $O(1)$ | $O(1)$ |
| Update belief after failure | $O(M)$ | $O(1)$ |
| Update cached regional weights | Not needed for basic implementation | $O(1)$ |
| Retrieve one cell probability | $O(1)$ | $O(1)$ |
| Materialize normalized map | Already available | $O(M)$ |

Use full normalization only when needed for visualization, logging or evaluation. The complexity claims exclude occasional numerical maintenance and output generation. Use float64, periodically reconcile cached sums against the weights and rescale all weights and caches together when necessary to avoid underflow. If the remaining mass is zero (or numerical cancellation is suspected), recompute the sum before deciding whether the observation is impossible under the model. A genuinely zero sum means the posterior is undefined; flag it explicitly instead of silently resetting the belief.

## 4. Probability support preprocessing

Bayesian updating multiplies existing weights by likelihoods. Consequently, if $b_0(x)=0$, then $b_t(x)=0$ for every subsequent well-defined posterior. A misspecified prior may therefore exclude the true target location permanently. The following operations let us study this support failure and potential recovery separately.

### 4.1 Probability cutoff (support corruption)

Use an absolute per-cell threshold $\tau\in[0,1]$ on the normalized prior. Define the removed and surviving sets from the original input map $b$:

$$
A=\{x\in V:0<b(x)<\tau\},\qquad H=\{x\in V:b(x)>0,\ b(x)\ge\tau\}.
$$

The removed mass is $m=\sum_{x\in A}b(x)$. Redistribute it evenly across all surviving positive cells:

$$
b_{\mathrm{cut}}(x)=\begin{cases}
b(x)+m/|H|, & x\in H,\\
0, & \text{otherwise}.
\end{cases}
$$

Mass is conserved because

$$
\sum_x b_{\mathrm{cut}}(x)=(1-m)+|H|\frac{m}{|H|}=1.
$$

Example: $[0.01,0.09,0.30,0.60]$ with $\tau=0.10$ becomes $[0,0,0.35,0.65]$.

Use $\tau=0$ to disable the cutoff. If no cells are removed, leave the map unchanged. If no positive cell survives, reject the threshold as invalid. Apply the cutoff once before search, never after each Bayesian update.

### 4.2 Probability floor (support correction)

Let $b$ now denote the prior after any cutoff. Define

$$
V_0=\{x\in V:b(x)=0\},\qquad V_+=\{x\in V:b(x)>0\}.
$$

Allocate a configurable total mass $\epsilon$ uniformly across valid zero-probability cells, scaling positive cells proportionally:

$$
b_{\mathrm{floor}}(x)=\begin{cases}
\epsilon/|V_0|, & x\in V_0,\\
(1-\epsilon)b(x), & x\in V_+,\\
0, & x\notin V.
\end{cases}
$$

Since the original positive cells sum to one,

$$
\sum_x b_{\mathrm{floor}}(x)=\epsilon+(1-\epsilon)=1.
$$

Example: $[0,0,0.35,0.65]$ with $\epsilon=0.01$ becomes $[0.005,0.005,0.3465,0.6435]$, assuming all four cells are valid.

Rules:

- Apply the floor only once, before search begins.
- Invalid cells must remain zero.
- If no valid zero-probability cells exist, return the original map unchanged.
- Use $0\le\epsilon<1$ so existing positive support is preserved; default $\epsilon=0$ (disabled).
- The floor does not guarantee that a search policy will visit every valid cell within a finite budget.

### 4.3 Preprocessing order

Recommended order (explicitly configurable for experiments):

1. Establish the valid-cell mask and a separate normalized ground-truth distribution.
2. Generate the initial prior using the selected corruption, such as spatial displacement.
3. Enforce the mask and normalize the prior over valid cells; reject an all-zero or invalid prior.
4. Apply the optional probability cutoff to create support failure.
5. Apply the optional probability floor to test support correction.
6. Initialize weights, global mass and cached regional masses.
7. Start search and perform sequential Bayesian updates for adaptive strategies only.

Cutoff precedes floor because the former intentionally removes support and the latter tests whether restoring a small amount of support improves recovery. Neither operation is repeated during search. Preserve the ground truth unchanged when corrupting or correcting the prior. For fixed-versus-adaptive comparisons, use the same preprocessed prior for both strategies unless preprocessing is itself the experimental variable.

## 5. Parameters

| Parameter | Meaning | Initial setting |
|---|---|---|
| `P_D` | Detection probability conditional on target being in observed cell | Configurable; 0.8 used only in examples |
| `footprint` | Cells directly observed at each detection attempt | Single current cell |
| `valid_mask` | Boolean grid indicating valid cells | Supplied by environment |
| `epsilon` | Total mass assigned to valid zero-probability cells | 0 (disabled) |
| `tau` | Absolute probability cutoff | 0 (disabled) |
| `normalization_mode` | Explicit reference update or lazy normalization | Lazy (recommended) |
| `dtype` | Numeric representation of weights | float64 (recommended) |

## 6. Phase 3 implementation deliverables

- `detection_model.py`: detection likelihood, simulated observation, sequential Bayesian updates, running global and regional masses, normalized probability accessors.
- `probability_support.py`: valid-mask handling, cutoff, floor, preprocessing and validation.
- Tests: compare lazy updates to explicit NumPy Bayesian updates across repeated and different-cell observations; verify normalization, regional-cache consistency, valid masks, mass conservation, disabled operations, empty zero sets, cutoff removing all support, $P_D=0$, $P_D=1$ and impossible observations.

This document specifies the agreed model and proposed implementation. The code modules and tests have not yet been implemented or benchmarked. Numerical maintenance thresholds and the experimental baseline value of $P_D$ remain to be chosen. The cutoff-before-floor ordering and strict cutoff inequality are recommended conventions, rather than previously confirmed decisions.
