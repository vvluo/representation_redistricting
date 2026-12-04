# Standard performance measures

One name and one definition per measure, used in every results report. Code names are in
`backticks`. "Lower is better" or "higher is better" is stated for each.

## 0. Which maps are scored

| Name | Meaning |
|---|---|
| **start** | The held-out starting map of a rollout: one of the 16 evaluation starts, random valid ReCom maps. Every method is compared from the same starts. |
| **best** | The highest-J *valid* map seen during the rollout. If repair succeeds, the repaired final map is also a candidate. Results are reported on **best** unless stated otherwise. |
| **final** | The map at the last step (may be outside the 1% tolerance). |
| **enacted** | The 2024 congressional map (CD119), as a reference. |
| **random** | A ReCom ensemble of valid maps, used as the baseline distribution. |

A map is **valid** when all three of these hold:
- every district is within ±1% of ideal population (`within_tol`);
- every district is contiguous;
- every district's Polsby-Popper (PP) score is ≥ 0.05 (`valid_pp_min`).

**Ways of playing a rollout:**

| Name | Meaning |
|---|---|
| `agent` | The policy takes its most likely move each step. |
| `agent_sample` | The policy samples its move each step. This is the version reported. |
| `greedy` | Always take the move with the highest one-step reward. No learning. |

**Offline search arms** (greedy search, no learning):

| Arm | Moves | Annealed |
|---|---|---|
| A | flips | no |
| B | flips + patches | no |
| C | a previewed-ReCom phase, then B | no |
| D | as B | yes |
| E | as C | yes |
| F | as A | yes |

## 1. Headline measures (report these every time)

### 1a. Objective gain: did it optimise what it was rewarded for?
- **J** = Σ_k w_k φ_k: the weighted objective of a map, under the run's own weights. Higher is better.
- The weights are *normalized*: each nominal weight is divided by that term's typical change per move.
- The terms φ_k are listed in §3.
- **gain** = J(best) − J(start). Higher is better.
- **rel** = gain ÷ (J(greedy A) − J(start)): gain relative to flips-only greedy from the same start, all scored under one weight set. 1 = as good as greedy; above 1 = better.
- **beat %** = share of rollouts where J(best) > J(reference). The reference must always be named, e.g. "beats B in 89%".

### 1b. Target-group cut: are the rewarded groups kept together?
- **`cut_<group>`** = share of a group's *pair weight* that district lines cut. Lower is better. 0 = no pair split.
  - Pairs are nearby high tracts of the group, weighted by shared border or closeness (`rl/pairs.py`).
  - Scored one group at a time, with no dissimilarity gate, so groups compare directly.
- **Groups reported:** `black`, `hispanic`, `asian`, `native`, `poverty`. Also, for spillover, groups that are *not* rewarded: `snap` (food), `uninsured` (health), industry groups.
- Always state whether the group was **rewarded** in that run.

### 1c. Community splitting: are real communities kept whole? (not rewarded; the external check)
Based on submitted communities of interest (COIs), where we have them: OH, MI, MO, WI, UT, GA, NC, TX.

For each community c:
- k_c = the fewest districts c's population could fit in;
- M_cd = the number of its people in district d;
- q_cd = M_cd ÷ the community's population.

The three measures (lower is better for all):
- **F** = people-weighted mean over communities of F_c, the share of a community's people outside its k_c largest pieces. 0 = no community split beyond the minimum.
- **H** = people-weighted mean of the entropy of q_c, above the least attainable. "Bits needed to name a resident's district."
- **ESI** = people-weighted mean of 1/Σ_d q_cd², above the least attainable: the effective number of districts a community spans, beyond the minimum.

Unlike F, H and ESI also charge for spreading the remainder over several districts.

`F_<group>` is F restricted to communities aligned with a group, e.g. `F_black`.

### 1d. Political boundaries: are counties and cities kept whole?
| Name | Definition | Better |
|---|---|---|
| `county_excess` | Σ over counties of max(0, districts touching the county − k_c), where k_c = ⌈county pop ÷ ideal⌉ | lower |
| `counties_split` | number of counties touching more than one district | lower |
| `county_cut` | share of within-county tract border that district lines cut | lower |
| `county_out` | share of the state's people outside their county's k_c largest district pieces (people-weighted; an extra piece of a big county costs its population) | lower |
| `place_excess`, `places_split`, `place_cut` | the same for localities (incorporated places; also townships in MI and WI) | lower |

The reward terms `county_pieces` and `place_pieces` are the *negatives* of these excess counts; the reward term `county_out` is the negative of the measure.

### 1e. Validity and shape (must hold; reported, not ranked)
- `within_tol`, `contiguous`.
- **`min_pp`, `mean_pp`**: Polsby-Popper, 4π·area ÷ perimeter² per district (0–1). Higher is better.

## 2. Context measures (report when relevant)

| Name | Definition |
|---|---|
| **pct vs random** | Share of random ensemble maps that score *better* on a measure. 0 = better than every random map; 0.5 = typical. |
| **vs enacted** | The same measure scored on the enacted map, side by side. |
| `moved` | Share of population whose district changed, start → best, after matching the end map's districts to the start's by maximum population overlap (otherwise a ReCom redraw that swaps two labels counts as moving everyone in both districts). Measures how far a rollout travelled. |
| `n_patch`, `n_recom`, `share_recomp` | Larger moves used per rollout, or as a share of moves in training. |
| `cracked_<family>` | Groups that could have a district at their representation share τ but have none. |
| `rep_pp_<family>` | Mean PP of the districts that represent a family's groups. |
| `repair_moves`, `best_from_repair` | Population repair activity. |
| training: `sps`, `entropy`, `explained_var` | Speed (steps/s), policy randomness, critic fit. |

## 3. Objective terms φ_k (the reward is Σ w_k Δφ_k; only weighted terms pay)

Each term is written so that higher is better: costs are stored as negatives.

| Term | What it measures |
|---|---|
| `compactness` | mean PP over districts |
| `ppfloor` | penalty for any district with PP below 0.10 (0 at PP ≥ 0.10, 1 at 0.05, 2 at 0) |
| `excess` | −Σ population deviation beyond the final 1% tolerance |
| `population`, `maxdev` | population spread / worst deviation (not used in current runs) |
| `<family>` (quota) | −shortfall of districts reaching the representation share τ for the family's groups |
| `coh_<family>` | share of border between a group's tracts kept inside one district (gated) |
| `pair_<family>` | −cut pair weight per high tract, gate-weighted over the family's groups (the training version of `cut_<group>`) |
| `county_pieces`, `county_cut` | −county excess pieces, −share of within-county border cut |
| `county_out` | −share of people outside their county's k_c largest pieces (probe17) |
| `place_pieces`, `place_cut` | the same for localities |

**The gate**, applied to `coh_` and `pair_`: each group is scaled by how clustered it is, using the
dissimilarity index D. A group with D ≤ 0.25 gets 0, D ≥ 0.50 gets 1, linear between.

**Current reward (probe13–15):**
- compactness 2, excess 10, ppfloor 2;
- `pair_ethnicity` 8, `pair_poverty` 1;
- plus, depending on the arm: county 2+2 (pieces + cut), place 2+2 / 4+4 / 8+8 (pieces + cut).

## 4. Standard report layout

For each state and arm, the median over rollouts (seeds × starts), with the reference beside it (offline arm, random pct, enacted):

1. **gain / rel / beat %** (optimisation);
2. **`cut_<group>`** for rewarded groups, then for unrewarded groups;
3. **F** (with `F_<group>` where meaningful);
4. **`county_excess`, `place_excess`**;
5. **`min_pp`**, plus validity failures, if any.
