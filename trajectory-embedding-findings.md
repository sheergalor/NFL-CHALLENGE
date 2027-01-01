# Learned trajectory embeddings: does Combine movement style carry into NFL routes?

## Question

Hand-made Combine features (dash speed, size) predict receiver separation; the
route and wave drills summarised as peak speed did not. Could a representation
**learned from the raw trajectories** — rather than a few summary numbers —
find signal the hand features miss? This is the one place in the project where
a neural network has a legitimate job: learning a compact description of how a
player moves, from tens of thousands of game routes, and applying it unchanged
to his Combine drills.

## Data

Every trajectory is converted to the same fixed-length kinematic
representation: speed, acceleration and absolute turn-rate curves resampled to
24 points over the movement window, plus duration and path length (74 values).

| Source | Trajectories | Players |
|---|---:|---:|
| Combine drills (route drills + 40-yard dash), WR/TE | 2,324 attempts | 148 |
| NFL routes, snap → pass release, with separation | 46,149 | 143 |
| Players with both | 1,801 attempts / 37,362 routes | **115** |

## Method

Two encoders to 8 dimensions: **PCA** (linear) and a **small autoencoder**
(74→32→8→32→74, ReLU, 20 epochs). Players are split into five folds. For each
fold the encoder is fitted **only on training players' NFL routes** — no
Combine data, no labels — then applied to every trajectory, Combine and game.
All player-level models are fitted on training players and predict test
players **inside that fold's coordinate system**.

Tests:

- **Sanity.** Can the embedding identify route type on unseen players?
- **(a) Style transfer.** Per player-season, mean game embedding (8 dims; its
  odd/even reliability is checked) predicted from position alone vs position +
  Combine embedding vs position + a shuffled Combine embedding.
- **(b) Separation.** Player-season separation (≥ 50 routes; 163 player-seasons,
  90 players) predicted from position, + hand traits (dash speed, burst, height,
  weight), + Combine embedding, + both, + shuffled embedding.
- **(c) Matched drill.** The embedding of the Combine drill that mimics a route
  (GO drill → GO routes, CURL → HITCH, SLANT → SLANT, …) predicting separation
  on that route type.

## A pitfall worth recording

The first implementation fitted a separate encoder per fold and pooled the
embeddings across folds. It produced R² of 0.66–0.92 for "Combine embedding
predicts game embedding" and split-half reliabilities above 0.9. That was an
artefact: each autoencoder has an arbitrary latent space, and a player's game
and Combine embeddings shared their fold's offset, so the model was detecting
"same encoder", not "same athlete". PCA, being centred, was far less affected —
which is how the discrepancy was noticed. The corrected design keeps every
comparison inside one encoder's coordinates. The results below are from the
corrected run.

## Results

**Sanity.** Route type on unseen players: 34.5% correct vs 18.2% majority
class, both encoders. The embedding captures route shape.

**(a) Style transfer.** Game movement embedding dimensions are moderately
stable per player (odd/even reliability 0.23–0.67 PCA, 0.52–0.67 AE): there is
such a thing as a player's in-game movement style. The Combine embedding does
not predict it. Across the eight dimensions, test R² with the Combine
embedding is indistinguishable from R² with a shuffled embedding (PCA: mean
+0.09 vs +0.07; AE: +0.13 vs +0.10), and no better than position alone.

**(b) Separation** (RMSE, yards; predict-the-mean 0.453):

| Model | PCA | AE |
|---|---:|---:|
| Position | 0.454 | 0.454 |
| + hand traits | **0.418** | **0.418** |
| + Combine embedding (instead of hand) | 0.435 | 0.446 |
| + hand + Combine embedding | 0.437 | 0.448 |
| + hand + shuffled embedding | 0.435 | 0.427 |

Hand traits over position: +0.036 [−0.005, +0.069]. Embedding over hand
traits: **−0.019 [−0.036, −0.003]** (PCA), **−0.030 [−0.067, −0.000]** (AE) —
the learned embedding makes prediction *worse*, and by about as much as a
shuffled embedding does (−0.018, −0.009). Embedding alone over position:
+0.019 [−0.021, +0.051] (PCA) — weaker than the four hand numbers.

**(c) Matched drills** (RMSE, yards):

| Route | n | Position | + matched drill | + all Combine drills |
|---|---:|---:|---:|---:|
| GO | 100 | 0.451 | 0.455 / 0.446 | 0.421 / 0.420 |
| SLANT | 58 | 0.513 | 0.499 / 0.479 | 0.673 / 0.566 |
| HITCH | 93 | 0.444 | 0.446 / 0.446 | 0.442 / 0.450 |
| OUT | 74 | 0.409 | 0.412 / 0.412 | 0.416 / 0.410 |
| CORNER | 68 | 0.408 | 0.441 / 0.440 | 0.416 / 0.415 |
| CROSS | 94 | 0.621 | 0.625 / 0.618 | 0.577 / 0.574 |

(PCA / AE.) No consistent gain from the like-for-like drill; the small SLANT
improvement sits beside a large SLANT loss for the overall embedding, and GO/
CROSS gains from the overall embedding do not recur elsewhere. With 58–100
player-seasons per route these are within noise.

## Reading

- The raw-trajectory representation is valid (route type recoverable on unseen
  players) and in-game movement style is a real, stable attribute.
- **Combine movement style does not carry over to NFL movement style** at a
  detectable level with 115 players, and a learned embedding of the Combine
  drills adds nothing to — in fact subtracts from — four hand-made numbers
  when predicting separation. Linear and neural encoders agree.
- This closes the "maybe the hand features left signal on the table"
  hypothesis for receivers. The Combine information that reaches NFL separation
  is what the stopwatch and tape measure already capture.
- The style-transfer test is limited by 115 players and by the Combine setting
  itself: drills are run without a defender, at scripted depths, in shorts.
  Movement style under those conditions may simply not be the same quantity as
  movement style against coverage.

## Reproduce

```sh
python trajectory_features.py /path/to/extracted-data --output-dir trajectory-output
python trajectory_embedding_study.py /path/to/extracted-data \
  --trajectory-dir trajectory-output --output-dir trajectory-output
python -m unittest -v test_fixed_design
```

Requires PyTorch (run with 2.14). Outputs: `combine_trajectories.csv` /
`combine_vectors.npy`, `game_trajectories.csv` / `game_vectors.npy`,
`results.json`.
