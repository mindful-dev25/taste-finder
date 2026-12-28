# Taste finder

Learns someone's furniture taste from the pictures they pick, then finds pieces to match. No style quiz and no style labels.

**[Try the live demo](https://app--taste-finder--9d7zbjjd5sms.code.run)**

## How to use it

| 1. Pick what you love | 2. Choose between pairs |
|---|---|
| ![A grid of twelve furniture photos with two picked](docs/1-pick.webp) | ![Two pieces side by side under the question Which one is more you?](docs/2-compare.webp) |
| Two grids of 12 varied pieces. Pick any number, or none. | 16 quick pairs. Choose one, both or neither. |

| 3. See and edit your taste | 4. Get recommendations |
|---|---|
| ![Picks grouped into three sides, each with Less, Normal and More buttons](docs/3-taste.webp) | ![Recommended pieces, each showing the pick behind it](docs/4-recommendations.webp) |
| Your picks, grouped into the sides of your taste. Turn a side up or down, or remove a piece. | Filter by furniture type. Each match shows the pick behind it. |

## The machine learning

| Part | Technique | What it does here |
|---|---|---|
| **Visual embeddings** | SigLIP 2, PCA | Turns each photo into 320 numbers. Half have the furniture type averaged out, so liking three lamps doesn't just teach it "likes lamps". |
| **Preference learning** | Gaussian Process with a Laplace approximation | Learns from picks and pairs. Gives every piece a score and an uncertainty, and can hold several tastes at once. |
| **Relevance feedback** | Weighted evidence, Rocchio as the baseline | Every pick, skip and edit refits the model in milliseconds. |
| **Active learning** | BALD | Shows the pair whose answer should teach the most, leaning towards pieces they may like. |
| **Contextual bandit** | Dueling Thompson sampling | Tested as another way to choose pairs. BALD did better, so it isn't in the live demo. |
| **Recommendations** | Uncertainty-adjusted ranking, MMR | Finds strong matches that aren't all alike. |
| **Taste groups** | Average-link clustering | Splits the picks into separate sides. |

The learning code is plain NumPy, in [`backend/engine.py`](backend/engine.py).

<img src="docs/taste-map.png" width="380" alt="Map of the catalogue with the best matches in red and the picks circled">

*The whole catalogue after one session. Similar pieces sit together, redder means a better match, and circles are the picks.*

## What I evaluated, chose and rejected

**Chosen**

| Choice | Why |
|---|---|
| **SigLIP 2 embeddings, half type-corrected** | Compares pieces by how they look. Removing furniture type completely scored lower (37% against 46% on "look"). |
| **Gaussian Process** | Holds several tastes at once and knows how unsure it is, which active learning needs. |
| **BALD** | Learns more from each question than random pairs or Thompson sampling. |
| **Embeddings made ahead of time, model refitted after every answer** | Only small matrix maths is left to do live, so it needs no GPU and edits take effect right away. |

**Tested, then rejected**

| Option | Why not |
|---|---|
| **Rocchio** | Simple and strong early on, but one average can't hold two tastes. It fell behind by 22 screens. For a five-question product I'd choose it. |
| **Thompson sampling** | Found fewer good picks than BALD. It suits an ongoing feed, where every piece shown should also please. |
| **Mixing BALD and Thompson sampling** | No better than BALD alone, so I kept the simpler one. |

**Ruled out by reasoning, not tested**

| Option | Why not |
|---|---|
| **LinUCB** | Learns one straight-line taste, so it struggles when someone has two. |
| **Fixed style clusters** | They become style labels under another name. |
| **Determinantal Point Processes** | MMR gives enough variety with less code. |
| **Vector database** | 2,430 pieces fit in memory. I'd use pgvector from around 100,000. |

## Does it work?

Tested on 800 simulated designers and 2,430 pieces. "Look" designers have a taste defined by a different vision model (DINOv2). "Words" designers like pieces whose listing mentions words such as velvet or rustic. The table shows the share of 12 recommendations they would like after 22 screens.

| Method | Look | Words |
|---|---|---|
| Random pieces | 5% | 8% |
| Rocchio, showing more like the likes | 40% | 38% |
| Gaussian Process, Thompson sampling | 35% | 41% |
| Gaussian Process, BALD | 37% | 46% |
| **Gaussian Process, BALD, half type-corrected (live)** | **46%** | **49%** |

- The first two Gaussian Process rows use fully type-corrected photos.
- Standard error is about 1 to 1.5 points.
- Rocchio is just as good for about the first 12 screens on "look".
- Simulated designers aren't real ones. The next step is a test with real designers.

Run it again with `python scripts/04_benchmark.py --designers 400 --seed 200000`.

## Run it locally

```
pip install -r requirements.txt
cd frontend && npm ci && npm run build && cd ..
python serve.py            # http://localhost:8010
```

## Credits

Photos from [Amazon Berkeley Objects](https://amazon-berkeley-objects.s3.amazonaws.com/index.html) (CC BY 4.0, resized) and the [Cleveland Museum of Art](https://www.clevelandart.org/open-access) (CC0, background removed). Built with help from Claude Code.
