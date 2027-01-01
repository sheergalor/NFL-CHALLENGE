# Neural networks, trees and Combine traits

## Summary

The small neural network did **not consistently improve** 2025 prediction
when Combine traits were added: the result changed direction across three
random initializations. None of the tested neural networks beat a simple
context-only model on 2025 RMSE.

An extra-trees model did slightly better with traits than without them,
but still had a higher RMSE than the context-only model. These differences
are tiny relative to the roughly 1.45 EPA-per-play prediction error, and
the analysis remains exploratory.

## Data and method

The models use the same selected offensive plays and outcomes described in
[offense-lineup-findings.md](offense-lineup-findings.md): 18,273 plays from
2023, 24,217 from 2024 and 29,731 from 2025. All use pre-snap situation,
formation, offense and opponent. Except the context-only model, they also
use indicators for all 11 offensive player identities.

Each player-identity model is trained both without and with Combine traits.
The physical inputs are group averages for the **tracked competition-cohort**
WR, TE and offensive linemen, not measurements for every player on the
field. They include drill movement summaries and available conventional
speed and size measurements. Both variants include counts of tracked players
by group, so "without traits" does not mean without tracking-coverage
information. Missing physical values are imputed using training data.

Models:

- **Context ridge:** regularized linear model without player identities or
  physical measurements.
- **Player ridge:** regularized linear model with player identities.
- **Extra trees:** an ensemble of randomized decision trees, able to represent
  nonlinear relationships.
- **Neural network:** a one-hidden-layer ReLU network. Two configurations
  (16 units with alpha 50, or 32 units with alpha 500) are considered.

Each configuration is fitted on 2023 and selected by 2024 RMSE. The neural
network's number of epochs is also selected on 2024, with up to 30 epochs
and early stopping. Each selected model is then refitted on 2023-2024 and
evaluated on 2025. Preprocessing is fitted separately within each training
period. The network comparison was initially run with seed 2027; seeds 11
and 42 were added afterward as a sensitivity check, not as independent
holdouts. All three are reported below.

## 2025 results

Lower RMSE is better. The model was tuned to minimize RMSE, not MAE.

| Model | Combine traits | RMSE | MAE |
|---|---|---:|---:|
| Context ridge | No | 1.45465 | 1.00670 |
| Player ridge | No | 1.45537 | 1.00877 |
| Player ridge | Yes | 1.45565 | 1.00821 |
| Extra trees | No | 1.45630 | 1.01263 |
| Extra trees | Yes | 1.45583 | 1.01206 |
| Neural network, seed 11 | No | 1.45470 | 1.01361 |
| Neural network, seed 11 | Yes | 1.45540 | 1.01289 |
| Neural network, seed 42 | No | 1.45645 | 1.00555 |
| Neural network, seed 42 | Yes | 1.45595 | 1.01274 |
| Neural network, seed 2027 | No | 1.45588 | 1.01235 |
| Neural network, seed 2027 | Yes | 1.45504 | 1.01030 |

For the network, the difference between the no-traits and with-traits models
depends on initialization:

| Seed | RMSE improvement from traits | Game-bootstrap 95% interval |
|---|---:|---:|
| 11 | -0.00070 | [-0.00110, -0.00030] |
| 42 | 0.00050 | [-0.00044, 0.00135] |
| 2027 | 0.00083 | [0.00039, 0.00128] |

Improvement means **no-traits RMSE minus with-traits RMSE**; negative means
the version with traits was worse. Each model is trained and tuned
independently, so the two versions may also select different epoch counts.
The interval is conditional on those fitted models: it resamples games but
does not capture all team and player dependence, training randomness,
hyperparameter selection or the multiple comparisons made here.

The extra-trees traits comparison improved RMSE by 0.00046, with a
game-bootstrap interval of [0.00018, 0.00077]. This is a small
model-specific predictive result, not a causal estimate of physical traits.

On the 2024 tuning season, the network with traits had higher RMSE than its
no-traits counterpart for seeds 11 and 2027, and slightly lower RMSE for
seed 42. The mixed results make the initial positive 2025 finding unsuitable
as evidence of a stable benefit.

## What this means for coaching

The models can fit nonlinear patterns, but they have not shown they can
rank untried lineups or isolate chemistry. Nearly all 2025 lineups in this
sample were new combinations, and some players had not appeared in the
training sample. The tracked group averages also conceal individual
differences within each role.

The 2025 results were already inspected in earlier studies, and the
additional random seeds were tried after the first network result. An
independent future-season evaluation and a more targeted football outcome
would be needed before treating a pattern as reproducible. Even then,
observational comparisons would not establish what would happen if a coach
changed a lineup.

## Reproduce and attribution

See [README.md](README.md) for the command. Detailed settings, 2024
validation scores, 2025 metrics, lineup subgroups and bootstrap intervals
are in [results.json](nonlinear-lineup-output/results.json); per-play
predictions are in
[test_predictions.csv](nonlinear-lineup-output/test_predictions.csv).

Participation data is FTN Data via nflverse under
[CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/);
competition data has its own license and rules.
