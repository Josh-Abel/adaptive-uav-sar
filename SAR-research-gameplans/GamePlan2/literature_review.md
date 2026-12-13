# Phase 7 - Literature review and research positioning

**Project:** Adaptive UAV Search and Rescue Under Incorrect Initial Probability Maps  
**Research with:** Prof. Franz Kurfess  
**Review date:** 13 December 2026  
**Status:** Focused literature review; provisional research gap, not a systematic review or a claim of first publication.

## Executive summary

Bayesian search and search with unreliable priors are established research areas. Several papers already show that adaptive UAVs can cope with misleading information. The opportunity for this project is to isolate the effect of belief updating under different types and levels of prior error, compare it fairly with fixed and prior-independent search, and explain when recovery succeeds or fails. The zero-support case is especially useful because ordinary Bayesian updating cannot restore probability to an initially impossible stationary target location.

## 7.1 - Literature search

Search terms included UAV search inaccurate prior information, erroneous probability maps, robust target search, Bayesian wilderness SAR, prior misspecification, missing prior support, and fixed versus adaptive search. Searches covered publicly indexed scholarly publications and references in SAREnv. Papers were selected for relevance to prior quality, sensing-based adaptation, search controls or evaluation. The initial review reported eight core papers with accessible full paper text; the three original roadmap papers have now been checked directly against uploaded PDFs. Ten core papers are included. In the initial review, eight papers had accessible full paper text; the methods, experiments and conclusions relevant to this question were examined. The Ge paper was reviewed in its 2024 preprint version; an IEEE version also exists. This was a targeted search, without a formal database screening count or exhaustive citation-network review.

### Core papers

| ID | Reference and access | Main contribution | Evidence to revisit |
| --- | --- | --- | --- |
| A | Liu, S., Yao, W., Zhu, X., Zuo, Y., & Zhou, B. (2022). [Emergent Search of UAV Swarm Guided by the Target Probability Map](https://doi.org/10.3390/app12105086). Applied Sciences, 12(10), 5086. | Adaptive swarm search tested against misleading target information. | Sections 2.3-2.4, 5.2-5.4; Fig. 27. |
| B | Zhu, J., Zhou, X., Zi, Z., Xie, Y., Jiang, X., & Zhang, Z. (2026). [Cooperative Search Method of Multi-UAVs for Mountain Search and Rescue Missions](https://doi.org/10.3390/drones10070493). Drones, 10(7), 493. | Bayesian updates, a uniform-Gaussian mixture and exploration-promoting coordination. | Sections 3.1-3.2, 4.1, 4.3-4.5. |
| C | Bertuccelli, L. F., & How, J. P. (2005). [Robust UAV Search for Environments with Imprecise Probability Maps](https://doi.org/10.1109/CDC.2005.1583068). IEEE CDC. [Full text](https://skoge.folk.ntnu.no/prost/proceedings/cdc-ecc05/pdffiles/papers/2737.pdf). | Represents uncertainty about cell probabilities using Beta distributions; studies observation effort. | Sections II-V; Tables I-II. |
| D | Grøntved, K. A. R., et al. (2025). [SAREnv: An Open-Source Dataset and Benchmark Tool for Informed Wilderness Search and Rescue Using UAVs](https://doi.org/10.3390/drones9090628). Drones, 9(9), 628. | Standardized wilderness SAR maps and baseline comparison. | Sections 2-4; Figs. 5-6. |
| E | Waharte, S., & Trigoni, N. (2010). [Supporting Search and Rescue Operations with UAVs](https://www.cs.ox.ac.uk/files/3198/submission_waharte.pdf). International Conference on Emerging Security Technologies. | Online Bayesian belief updates and greedy, potential-field and POMDP search. | Section III, Algorithm 1, simulation and Fig. 7. |
| F | Ge, Z., Jiang, J., & Coombes, M. (2024). [Multi-UAV Search and Rescue in Wilderness Using Smart Agent-Based Probability Models](https://arxiv.org/html/2411.10148v1). arXiv:2411.10148v1. [IEEE version](https://ieeexplore.ieee.org/document/11240107). | Terrain-aware target prediction and adaptive search with moving targets. | Sections III-A.4, IV-A.3, IV-B-D. |
| G | Lin, L., & Goodrich, M. A. (2009). [UAV Intelligent Path Planning for Wilderness Search and Rescue](https://faculty.cs.byu.edu/~mike/mikeg/papers/LinGoodrichIROS2009.pdf). IEEE/RSJ IROS, 709-714. | Plans paths to collect probability mass within a flight-time limit. | Sections II, IV; Table I. |
| H | Fan, X., Li, H., Chen, Y., & Dong, D. (2024). [UAV Swarm Search Path Planning Method Based on Probability of Containment](https://doi.org/10.3390/drones8040132). Drones, 8(4), 132. | Plans static routes using target-location probabilities, imperfect sensing and resource limits. | Sections 1.3, 3.1.5, 5-6, 7 (conclusion). |

| I | Steckenrider, J. J., et al. (2026). [A Bayesian approach to offline autonomous aerial search path generation](https://doi.org/10.1016/j.inffus.2026.104219). Information Fusion 132, 104219. | Offline particle-filter search planning with non-detection updates. | Sections 3.1.4, 3.2, 4.2-4.3, 5; uploaded PDF. |
| J | Dantas, A., Shiguemori, E., & Chaves, A. (2026). [Maximizing Detection Probability in UAV Search Missions using Random-Key Optimizers](https://arxiv.org/abs/2611.12317). Preprint v1, 9 November 2026. | Controlled noise and bias, static and replanning comparisons. | Sections 5.4-5.7, 6; uploaded PDF. |

### Additional background identified (not scored in the core matrix)

These are useful follow-up references. Only the available abstracts or relevant excerpts were checked; their full experimental protocols were not coded.

- Bertuccelli & How (2006), [Search for Dynamic Targets with Uncertain Probability Maps](https://www.researchgate.net/publication/224639275_Search_for_dynamic_targets_with_uncertain_probability_maps). Extends imprecise probability maps to moving targets.
- [Robust Target Area Search Using Sets of Probabilities](https://doi.org/10.1016/j.dsp.2023.104195) (2023). Robustness to uncertain detection and false-alarm probabilities, a different form of misspecification.
- Stone et al. (2014), [Search for the Wreckage of Air France Flight AF 447](https://arxiv.org/abs/1405.4720). Practical application of posterior search planning after unsuccessful searches.
- [A Novel Path-Finding Approach for Maritime Search-and-Rescue Missions Incorporating Dynamic Probability of a Target Location](https://doi.org/10.1080/0305215X.2024.2446590) (2024 online). Normalized Bayesian redistribution after non-detection. Publisher full-text opening was blocked; relevant indexed equations were available.
- Lin & Goodrich (2010), [A Bayesian Approach to Modeling Lost Person Behaviors Based on Terrain Features in Wilderness Search and Rescue](https://doi.org/10.1007/s10588-010-9066-2). Background for constructing informed priors.

## 7.2 - Main findings

**A. Liu et al. (2022): closest direct precedent.** Their experiments include a predicted target that is absent and a target in an unexpectedly low-probability area. The swarm adapts and finds the unexpected target. This establishes related prior-error recovery, but the examples do not isolate map updating with an otherwise identical fixed-map control or sweep corruption severity. Their multiple-target cell probabilities are different from our normalized single-target posterior.

**B. Zhu et al. (2026): closest recent SAR precedent.** They use Bayesian sensing updates and a Gaussian-uniform mixture, and compare strategy variants on 100 shared environments. They explain that probability-only guidance can concentrate effort too narrowly. Their parameter study varies guidance and coordination parameters rather than controlled prior corruptions. The uniform mixture is related to our support repair, but no exact-zero target-location experiment was identified.

**C. Bertuccelli & How (2005): earliest close robustness precedent here.** Their uncertainty is about the estimated probabilities themselves. A Beta distribution allows the planner to account for different confidence levels and determine how much sensing is needed. This is complementary to deliberately giving our planner an incorrect location distribution.

**D. SAREnv (2025): benchmark foundation.** The paper evaluates four planners across 60 environments using common budgets and metrics. It provides realistic maps and a useful baseline, but its reported evaluation is not a corruption-recovery experiment.

**E-H: supporting methods.** Waharte & Trigoni provide precedent for a stationary-target Bayesian search with imperfect sensing. Ge et al. update a moving-target distribution using searched simulated agents and compare terrain-dependent prediction models. Lin & Goodrich and Fan et al. demonstrate probability-guided planning under resource constraints, useful precedents for static search controls.

**I. Steckenrider et al. (2026).** Section 3.1.4 (pp. 7-8, Eqs. 23-26) applies negative-observation likelihoods to particle weights in offline simulation. Section 4.2 compares uniform and Gaussian beliefs, canonical coverage paths and the greedy MHH planner; revisits occur when residual belief warrants them, including with moving targets. Section 4.3 varies sensor and planner parameters rather than spatial prior error. This is a close precedent for our update mechanism. For a stationary target with only non-detection feedback, an offline path planned along that branch can be equivalent to online decisions if models and decisions coincide; therefore offline versus online alone is not a sufficient novelty claim.

**J. Dantas et al. (2026).** Section 5.4, Table 3 reports correct 52.46%, uniform 37.60%, noise at 0.5/1.0: 48.39%/40.97%, and bias at 0.5/1.0: 44.50%/20.23% scan success. The exact corruption operators are not specified there. Section 5.5 compares static and replanning arms with shared scenarios, constraints and random numbers; Table 5 reports no significant isolated replanning benefit under that computational budget (Holm-adjusted p = 0.4258). Section 5.7 varies replanning frequency and solver budgets. Section 6 explicitly leaves Bayesian updating after empty observations for future work, despite describing dynamic probability-map updates earlier; do not equate route replanning with Bayesian inference. The model assumes certain detection and linear visit rewards. This is the closest precedent for the controlled prior-error question, but the reported prior-error and replanning experiments do not establish a fully crossed Bayesian recovery comparison.

## 7.3 - Literature comparison matrix

Y = directly addressed; P = partially addressed, analogous, or discussed without the exact experiment; N = not identified in the reviewed study. N is not proof of absence from all related work. The columns describe the published experiments or methods, not what their algorithms could theoretically do. Our column describes the project design, not validated results. Asterisks mark items whose full empirical extent still needs verification against experiment outputs.

| Research dimension | A | B | C | D | E | F | G | H | I | J | Ours |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Systematically incorrect prior | Y | P | P | N | N | P | N | N | N | Y | Y |
| Multiple types of prior corruption | P | N | N | N | N | N | N | N | N | Y | Y |
| Controlled corruption severity | N | N | P | N | N | N | N | N | N | Y | Y* |
| Online belief updating | Y | Y | P | N | Y | Y | N | N | P | N | Y |
| Fixed-map control | N | N | P | P | N | N | P | P | P | P | Y |
| Missing prior support | N | P | N | N | N | N | N | N | N | N | Y |
| Uniform prior comparison | Y | P | N | N | P | N | N | N | P | Y | Y |
| Matched coverage constraints | P | Y | P | Y | Y | P | Y | P | Y | Y | Y |
| Recovery conditions | P | P | P | N | P | P | N | N | N | P | Y* |

### Definitions and evidence behind the coding

| Dimension | Meaning for this review | Why partial scores were assigned |
| --- | --- | --- |
| Systematically incorrect prior | Deliberately create a discrepancy between prior and target truth. | B: random target placements and discussion of inaccurate priors, not a dedicated corruption protocol (4.1, 4.3). C: imprecise cell probabilities, not a spatial corruption (II-V). F: competing predictive models, not prescribed map corruption (IV). |
| Multiple types of prior corruption | Distinct corruption operators or families, tested separately. | A: two qualitative error cases (5.3.2), not a parameterized corruption taxonomy. |
| Controlled corruption severity | Vary the magnitude of prior error while holding the underlying task fixed. | C: varying Beta uncertainty/confidence, not controlled spatial-map error (IV-V). |
| Online belief updating | Observations revise a belief during search. | A uses cellwise updates (2.4), B uses recursive updates (3.2), C derives measurement posteriors (II-IV; dwell planning is offline), scored P under the stricter closed-loop routing definition, E recomputes beliefs (III), F removes searched simulated agents (III-A.4). G removes mass during hypothetical route generation; H describes residual POC but leaves secondary replanning as future work. Neither is scored as online feedback. |
| Fixed-map control | Compare a fixed prior policy against an updating policy while holding other search mechanics constant. | C compares observation-effort heuristics, D/G/H provide fixed-prior or offline planning precedents, but none implements the exact paired update-off control. |
| Missing prior support | Test a reachable true target assigned zero initial probability. | B uses a Gaussian-uniform mixture that prevents zero support for positive uniform weight (3.1); it does not explicitly test support loss and restoration. A's unexpected target is unlikely, not established as probability zero. |
| Uniform prior comparison | Compare an uninformative spatial prior with an informed prior. | A directly compares homogeneous per-cell beliefs with informed beliefs (5.2-5.3); this is not a normalized single-target uniform distribution. B/E define uniform initialization or prior-free alternatives but no isolated uniform-versus-corrupted-prior test was identified. C's uniform Beta distribution over a cell probability is not a uniform location prior. |
| Matched coverage constraints | Compare policies under shared search-effort limits and comparable environments; actual achieved coverage may differ. | A shares time horizons but the wrong-prior examples are not a paired cross-policy corruption experiment. C has an equal-look comparator but other budgets differ. F shares mission conditions but exact target/seed pairing is not established. H uses common task constraints in route planning, but full pairing is not established. D/E/B/G have common resource limits for their core comparisons. |
| Recovery conditions | Identify conditions that enable or prevent recovery from a wrong prior. | A shows examples; B discusses exploration failure; C studies confidence and sensing effort; E reports greedy/local trapping; F compares model/terrain effects. These are informative but not the exact controlled recovery analysis. |

### Evidence for new columns and revised C rating

- I: Sections 3.1.4 and 4.2 show offline non-detection updates (P), canonical fixed-route comparators (P), uniform/Gaussian cases (P), and common simulation and completion criteria (Y, not equal realized coverage). No controlled wrong-prior, support-loss or recovery experiment was identified (N).
- J: Section 5.4 directly tests two error families at two levels and includes uniform comparison (Y). Section 5.5 uses common constraints and random numbers (Y), and static/replanning controls (P: not a Bayesian-update toggle). Section 6 explicitly defers Bayesian updates (N); no exact-zero support experiment identified (N). Failure under bias and replanning sensitivity are partial recovery evidence (P).
- C: Sections II-V establish Beta-Bernoulli measurement updates but not closed-loop route adaptation (P). The uncertainty strength changes at fixed mean; this is not a spatial corruption. Table II compares observation allocation at equal total looks for one comparator. A uniform Beta distribution is not a uniform spatial prior.

## 7.4 - Research gap and conclusion

The reviewed studies establish that search can use imperfect priors and adapt after observations. The clearest gap in this set is a unified evaluation that isolates the effect of belief updating across defined prior corruptions, target positions, support conditions and search budgets.

Our research should answer: **Under what conditions does online Bayesian belief updating improve stationary-target UAV search when the initial location distribution is wrong, and when is exploration or support repair required?**

The proposed contribution is the experimental characterization of recovery and failure, rather than a new Bayesian update equation. Our design separates hidden target truth from the planner's prior; uses clean and corrupted maps, fixed and adaptive strategies, and a prior-independent baseline; and compares matched scenarios under equivalent effort constraints. The probability-floor sensitivity and diagnostic target categories allow us to distinguish severe underestimation from outright loss of prior support. The existing Phase 6 design provides a starting point for this analysis.

### Why zero support matters

For a stationary target at cell x and a history of observations z, the posterior is proportional to the initial probability p0(x) times the likelihood of z given x. If p0(x) = 0, the posterior remains zero for any observation history with a positive normalization constant. Negative observations elsewhere cannot restore that missing support. An exploratory or coverage-driven policy can still physically visit and detect the target if the detection model permits it; support repair can allow the belief-driven policy to prioritize it. Neither guarantees detection within a finite budget.

### Suggested analysis priorities

1. Compare the fixed and adaptive policies on the same corrupted maps and targets, with the same movement/sensing rules and effort budget.
2. Compare both against the prior-independent baseline; quantify performance by error family, error magnitude (where available), and target category. Do not assume the seven maps alone establish a full severity response.
3. Analyze exact-zero and low-positive prior support separately, with the floor disabled/enabled and across epsilon values. Report target visitation, detection and failure mechanisms; posterior rank is not equivalent to mission success.
4. Report paired differences and uncertainty, including failures and the limits of inference from selected diagnostic targets. Confirm results on independent maps and realistic SAREnv scenarios before broad generalization.

### Proposed paper positioning

Prior work has investigated uncertain probability maps and adaptive UAV search, including examples of recovery from inaccurate target information. This study examines how the type and magnitude of initial belief error, target support and search-policy design affect recovery under matched resource constraints. By isolating belief updates and comparing prior-dependent and prior-independent search, the study aims to characterize the mechanisms that enable or limit recovery.

## Limitations and next steps

This is a focused initial literature review. No claim of being the first study is justified by these sources alone. Database-level screening, forward and backward citation checks, examination of the final Ge publication, and full-text review of the additional background papers remain useful before submission. The full Phase 7 roadmap is now available and its three original papers have been directly checked. Remaining novelty uncertainties include whether other search-theory studies cross prior error with update controls, whether support repair has already been evaluated under equivalent conditions, and whether our results generalize beyond selected synthetic targets. Dantas et al. already establish degradation under controlled bias and noise, so that observation alone is not novel. Offline Bayesian planning may coincide with online negative-only search under identical deterministic conditions; novelty must rest on controlled recovery characterization, not the online label. Phase 6 outputs have not been independently audited in this update. No new simulator experiments were run or empirical findings attributed to this project. The reviewed studies use different target models and resource units, so their numerical outcomes should not be compared directly with ours.
