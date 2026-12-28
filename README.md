# Taste finder

Learns someone's furniture taste from the pictures they pick, then finds pieces to match.
No style quiz, no style labels. Two quick photo grids, then a run of "which one is more you?"

## Run it

```
pip install -r requirements.txt
cd frontend && npm ci && npm run build && cd ..
python serve.py            # http://localhost:8010
```

Tests: `pip install -r requirements-dev.txt && python -m pytest`

A `Dockerfile` is included for hosting. The server needs no GPU, database or API key.

## How it works

| Question | Choice |
|---|---|
| How is a photo represented? | SigLIP 2 image vector, reduced to 320 numbers. Half has the furniture type averaged out, so three lamps don't teach it "likes lamps". Half is left as it is. |
| How is taste represented? | A Gaussian Process over the whole catalogue. Every piece gets a score and an uncertainty. |
| How do answers change it? | A pick is evidence for that piece and similar ones. A pair is evidence that one beats the other. "Not picked" in a grid counts as a faint no (0.25). The model is refitted from all answers every time. |
| What is shown next? | First, 12 very different pieces, twice. Then the pair whose answer should teach the most (BALD), leaning towards pieces they may like. |
| Exploring or exploiting? | The questions explore. The results page exploits. Every fourth pair is random, as a fair test of the model's guesses. |
| Conflicting tastes? | The model can have several separate high spots, so loving warm oak and cold steel isn't averaged into something they'd hate. Picks are grouped into sides they can turn up, turn down or edit. |
| Recommendations? | Score minus a little uncertainty, then best-but-different selection so the page isn't twelve copies of one chair. Each one names the pick behind it. |
| Speed? | Vectors are computed ahead of time. Measured on my computer: about 6 ms to choose the next pair and 8 ms for the results page after 16 pairs. The next screen is fetched while the person is still looking. |

The API is stateless. The browser keeps the answers and sends them each time, so any copy of the server can answer any request and no personal data is stored.

## What I compared

There are no real users yet, so `scripts/04_benchmark.py` simulates designers in two ways, and the model never sees how:

- **Look:** likes 1 to 3 visual neighbourhoods in a *different* vision model (DINOv2)
- **Words:** likes pieces whose shop listing mentions 1 or 2 words such as velvet, rustic or brass. No vision model is involved.

They answer with noise. 400 designers of each kind, never used for tuning, on 2,478 pieces. Both methods were tuned on a separate group.

**Share of the 12 recommendations the designer would like, after 2 grids and 20 pairs**

| Method | Look | Words | Tastes covered (look / words) |
|---|---|---|---|
| Random pieces | 5% | 8% | |
| Rocchio, showing more like the likes | 39% | 38% | 45% / 64% |
| Gaussian Process, random pairs | 29% | 39% | 55% / 72% |
| Gaussian Process, Thompson sampling | 34% | 38% | 55% / 73% |
| Gaussian Process, most informative pair | 37% | 47% | 60% / 78% |
| **Same, half type-corrected photos (ships)** | **48%** | **46%** | **61% / 75%** |

Standard error is about 1.2 to 1.5 points. "Tastes covered" is for people with two or more tastes: how many of them show up in the 12 picks.

## What the tests changed

- **The simple method is good early on.** After 5 screens Rocchio is level or slightly ahead on "look". The Gaussian Process only pulls clearly ahead from about 16. For a five-tap product I'd ship Rocchio.
- **I expected to remove furniture type completely.** The test said half is better, so that's what ships.
- **I planned to mix two ways of choosing pairs.** Always asking the most informative question beat the mix.
- **Grey museum backdrops were a trap.** The model could learn "likes grey backdrops" and call it a love of antiques, so I cut those pieces out onto white.

## What I rejected

- **Style categories and quizzes:** the brief rules them out, and they lose the nuance.
- **LinUCB:** a similar idea with one straight-line taste, so it struggles with people who have two.
- **K-means taste clusters set in advance:** they become style categories under another name.
- **A vector database:** 2,478 pieces take under a millisecond to scan in memory. I'd use pgvector from around 100,000.
- **Determinantal Point Processes:** best-but-different selection does the same job here with less code.

LinUCB, K-means and Determinantal Point Processes were rejected by reasoning, not tested.

## Limits

- Simulated designers are not real ones. The next step is a small test with real designers, using the random check pairs as the score.
- The benchmark asks an informative question every time. The app swaps one in four for a random check, so it learns a little more slowly.
- Nearly all rug photos are room scenes, so rug results may partly follow the room. I capped rugs at 120.
- The catalogue is mostly mainstream shop furniture, not gallery pieces.
- For a much bigger catalogue, scoring should run on the few thousand nearest pieces rather than all of them.

## Photos

[Amazon Berkeley Objects](https://amazon-berkeley-objects.s3.amazonaws.com/index.html) (CC BY 4.0, resized) and the [Cleveland Museum of Art](https://www.clevelandart.org/open-access) (CC0, background removed).

Built with help from Claude Code.
