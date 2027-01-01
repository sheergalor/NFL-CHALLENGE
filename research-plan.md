# Research plan: Predicting player combinations for football strategies

## 1. Research goal

**Main question:** Can Combine tracking data help identify which player combinations are likely to perform well in a given football situation?

The long-term goal is a decision-support tool:

> Given a strategy, game situation and available players, rank plausible combinations and show the uncertainty behind each recommendation.

We will begin with **pairs of wide receivers**, then consider other positions and larger groups only if the pair approach works.

---

# Part I - Receiver pairs: detailed plan

## 2. Define the first question

> For offensive plays in shotgun formation, do the Combine movement traits of two receivers help predict offensive performance beyond their individual traits?

Starting with one formation keeps the first study focused. Here, "strategy" initially means a **coarse, observable context** - shotgun formation and the game situation - not a complete playbook concept. Later we can investigate specific route combinations if the data supports them.

### First outcome

Use **offensive expected points added per play (EPA)**. EPA captures how a play changes the offense's expected scoring value.

EPA reflects the entire offense, not just the receivers. We must therefore control for context and avoid interpreting it as an individual player grade.

### Unit of analysis

One row represents:

- One regular-season play.
- The two eligible tracked receivers on that play.
- Their pre-draft Combine features.
- The formation and game situation.
- The play's EPA.

For the initial experiment, retain plays with **exactly two receivers from the competition cohort** on the offense. Other receivers may also be on the field. This avoids assigning the same outcome to multiple selected pairs, but limits the sample and makes it less representative.

## 3. Check feasibility before modeling

The dataset describes tracking for a cohort of 510 prospects, not every player in every game. Consequently, the number of usable receiver pairs may be small.

### Tasks

1. Filter `games.csv` to **regular-season games** in 2023-2025.
2. Identify receivers in `players.csv`.
3. Check how many have usable Combine tracking.
4. Join `player_play.csv` to find receivers on the same team and play.
5. Count qualifying shotgun plays per pair, team and season.
6. Measure missing data for EPA, formation and Combine drills.
7. Check whether enough different pairs and teams remain in each season.

### Decision

- **Enough diverse data:** Continue with pair modeling.
- **Few plays per pair but several pairs:** Use strongly regularized models of *player traits*, not a separate estimated effect for every pair.
- **Too little data:** Broaden from shotgun to a small, predeclared set of formations, or compare complementary receiver profiles descriptively. Report the limitation rather than presenting unsupported recommendations.

We cannot know which path applies until the data is downloaded and counted.

## 4. Prepare the data

### Sources

| Source | Purpose |
|---|---|
| Kaggle `players.csv` | Identify players and positions |
| Kaggle `combine_tracking.csv` | Derive pre-draft movement characteristics |
| Kaggle `combine_results.csv` | Conventional athletic measurements for comparison |
| Kaggle `player_play.csv` | Participants, game context and EPA |
| Kaggle `games.csv` | Season and regular-season filter |
| Kaggle `game_tracking_*.csv` | Optional in-game movement analysis |
| [nflverse participation](https://nflreadr.nflverse.com/reference/load_participation.html) | Identify other players present on a play |
| [nflverse players](https://nflreadr.nflverse.com/reference/load_players.html) | Map player IDs between sources |

### Join and quality checks

- Join Kaggle player records using `nfl_id` and plays using `game_id` plus `play_id`.
- Confirm that each play has one consistent EPA and game context before constructing pairs.
- Where nflverse is used, map Kaggle player IDs to nflverse `gsis_id`; verify the game-ID crosswalk and play-ID matches rather than assuming they are identical.
- Check match rates, duplicate keys and missing values.
- Keep nullified plays and unusual play types under an explicit, consistent filtering rule.
- Document what is excluded and why.

The [nflverse player release](https://github.com/nflverse/nflverse-data/releases/tag/players_components) is useful for player identity; it does not itself tell us who played together.

## 5. Build receiver features

### A. Individual Combine features

Derive features from **player** tracking frames, separating them from any ball records:

- Initial acceleration during a comparable drill.
- Peak or high-percentile speed.
- Speed retained through a turn.
- Deceleration and re-acceleration around direction changes.
- Total path length and drill duration, where comparable.

Calculate features within the same drill type, and check how attempts are combined. Do not compare unlike drills as though they were identical. Account for missing drills and measurement noise.

Use conventional Combine results - such as the 40-yard dash and shuttle - as a baseline. This lets us test whether tracking adds value beyond standard measurements.

### B. Pair features

For each trait, construct interpretable features such as:

- Each receiver's individual value.
- The difference between the two receivers.
- An interaction between their values.

For example, the model can test whether a difference in acceleration matters **after accounting for each receiver's acceleration**. A large difference is not assumed to be good; the data must support that.

Because the two receivers form an unordered pair, features should not change merely because their names are swapped. If roles are later assigned - such as deep and crossing receiver - features can instead be role-specific.

### C. Context features

Use only information available at the time of the intended decision, such as:

- Formation.
- Down and yards to go.
- Field position, score and time remaining.
- Team, opponent and season.
- Quarterback or other available lineup context, where feasible.

The initial recommendation is conditional on a **known or planned formation**. Do not use actual post-snap routes, targets, separation or outcomes as inputs to a pre-play recommendation.

## 6. Compare models

Use the same eligible plays and the same evaluation periods for all models.

| Model | Inputs | Purpose |
|---|---|---|
| **Context baseline** | Game situation and formation | Establish the difficulty of the task |
| **Individual model** | Context + individual receiver traits | Estimate value without pair interactions |
| **Pair model** | Individual model + Combine trait interactions | Test whether combinations add predictive value |
| **Conventional-metrics pair model** | Context + standard Combine measurements and interactions | Test whether tracking improves on ordinary Combine numbers |

Begin with an interpretable, regularized regression. Consider a more flexible model only if the sample supports it and its improvement survives validation.

The central test is **pair model versus individual model**. A model that merely prefers two fast receivers has not demonstrated an additional pairing effect.

## 7. Validate honestly

### Time-based evaluation

1. Train on **2023**.
2. Use **2024** to select features and tune the model.
3. Refit using 2023-2024 and evaluate once on **2025**.

If a season has insufficient data, use earlier-to-later game splits and report the change.

### Separate evaluation questions

- **Known pairs, later games:** Can the model predict future performance of combinations it has previously seen?
- **Unseen pairs:** Can it generalize to a new pairing of players?
- **Unseen players:** If enough data exists, can it generalize to a player excluded from training?

Report play counts and pair counts for each group. A model that works for established pairs may not work for a newly drafted combination.

### Measures

- Prediction error on held-out plays.
- Improvement over the individual-only model.
- Whether average predicted outcomes agree with actual outcomes across groups.
- Uncertainty intervals using resampling that respects games or other relevant clusters, rather than treating every play as independent.
- Stability across teams, seasons and reasonable changes to the sample.

A lack of reliable improvement is a valid research result.

## 8. Produce a coach-facing recommendation

For a specified situation, compare eligible pairs using the same context:

| Input | Example |
|---|---|
| Formation | Shotgun |
| Situation | Second down, medium distance |
| Available receivers | Players A, B and C |
| Output | Predicted EPA for A-B, A-C and B-C, with uncertainty |

Only rank candidates with sufficient feature coverage and similarity to situations represented in training. If evidence is weak, show **"insufficient confidence"** rather than a confident ranking.

These are **model estimates, not guaranteed improvements**. Coaches may have selected certain pairs for reasons unavailable in the data, including injuries, opponent matchups and play design.

## 9. Optional second analysis: route combinations

If pair counts and route data are sufficient, extend the question:

> Which receiver traits work well together for a specified pair of route roles?

Use `route_ran` to study historically observed route combinations. For recommendations, treat the routes as **planned inputs**, not as information known to have occurred. Compare only route combinations with sufficient historical support, and acknowledge that observed routes may differ from the original play call.

---

# Part II - Extend to other combinations

## 10. Offensive-line pairs

**Question:** Are adjacent linemen with complementary Combine movement profiles associated with lower pressure?

- Identify eligible guard-tackle or center-guard pairs.
- Use formation and snap-position information where available to verify adjacency.
- Examine pressure allowed or play-level EPA.
- Repeat the baseline-versus-pair interaction test.

**Feasibility risk:** Few adjacent pairs may both be in the tracked cohort.

## 11. Pass-rush pairs

**Question:** Do combinations of rushers with different acceleration and turning traits generate more pressure?

- Identify defensive-line pairs on the field.
- Compare individual traits and trait interactions.
- Use pressure or quick pressure where the outcome and participation are sufficiently complete.
- Account for opponent, situation and defensive context.

**Feasibility risk:** Blocking, blitz calls and the rest of the defensive front affect the result.

---

# Part III - From pairs to larger units

## 12. Rank combinations of three or more players

If pair predictions hold up, investigate receiver groups or defensive fronts:

1. Generate position-valid candidate groups.
2. Estimate group performance in a specified situation.
3. Include uncertainty and data-support warnings.
4. Compare with historical choices and simpler selection rules.

**Important:** We cannot assume that adding pair scores produces a valid team score. Three-player interactions and scheme constraints need their own evidence and validation.

---

# Part IV - Competition deliverables

## 13. Final writeup and notebook

The final submission should include:

1. Football problem and coaching decision.
2. Data sources, joins and sample limitations.
3. How Combine tracking features were built.
4. Comparison with individual-only and conventional-metric baselines.
5. Held-out results and uncertainty.
6. An illustrative recommendation.
7. Limitations, including selection bias and the difference between prediction and causation.

Potential visuals: a pair-data coverage chart, Combine trait plots, model comparison, and one example recommendation with uncertainty.

## 14. Suggested order before the January 6 deadline

| Phase | Priority |
|---|---|
| Download data and audit pair counts | **First** |
| Build receiver-pair dataset and simple baseline | High |
| Add pair interactions and validate on later games | High |
| Create results, visuals and writeup | High |
| Route roles or additional positions | Only if the first study is feasible and validated |

**Immediate next step:** authenticate with Kaggle, download the dataset, and produce the feasibility counts in Section 3. That will determine whether receiver-pair recommendations are supportable.
