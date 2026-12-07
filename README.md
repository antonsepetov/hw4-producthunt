# Can AI Spot a Hit Product Launch?

Machine learning project for 15.561 HW 4 (AI-Assisted Machine Learning
Project). A model reads how a new product describes itself on
[Product Hunt](https://www.producthunt.com) (name, tagline, description,
topics and launch time) and predicts whether it will finish in the top 5
on its launch day, before any votes come in. It is compared with two
non-AI rules of thumb and with a model that cannot read text.

Webpage with the findings: https://antonsepetov.github.io/hw4-producthunt/

**Headline result (2024 launches, never seen in training):** the model's
daily top-5 picks were real hits 20% of the time, compared with 12% for
the best rule of thumb and 4% for a random guess.

## Repository layout

| Path | What it is |
|---|---|
| `src/config.py` | Paths, study window, train/validation/test dates, settings |
| `src/download_data.py` | Downloads the dataset from Kaggle (data is not stored in this repo) |
| `src/prepare.py` | Cleans the data, builds the top-5 labels and the time split |
| `src/features.py` | Inputs known before launch: text, topics, timing |
| `src/models.py` | The two non-AI rules and the three ML models |
| `src/evaluate.py` | Metrics and day-level bootstrap confidence intervals |
| `src/train_evaluate.py` | Tunes, trains and evaluates every model; drift check |
| `src/make_figures.py` | Charts and error-analysis tables for the webpage |
| `src/predict.py` | Launch checker: scores a new launch, with input checks |
| `src/export_web_model.py` | Exports the text model to JSON for the webpage's launch checker |
| `tests/test_pipeline.py` | Tests for labeling, leakage protection and input errors |
| `outputs/` | Result tables (CSV) written by the scripts |
| `docs/` | The webpage (GitHub Pages) and its charts in `docs/figures/` |
| `docs/checker.js`, `docs/model/text_model.json` | In-browser launch checker and the model weights it uses |
| `.claude/skills/python-docstrings/` | The course docstring skill used to document the code |

## Reproduce the results

Tested with Python 3.9 on macOS. Run from the repository root.

1. Create and activate a virtual environment, then install the pinned packages:

   ```bash
   python3 -m venv .venv
   source .venv/bin/activate
   pip install -r requirements.txt
   ```

   On Windows, activate with `.venv\Scripts\activate`.

2. Download the data (about 80 MB zipped, 290 MB unzipped). No Kaggle
   account was needed at the time of writing. If the download fails, get
   `producthunt_posts.csv` manually from the
   [Kaggle page](https://www.kaggle.com/datasets/mathisco01/product-hunt-launches)
   and put it in `data/raw/`.

   ```bash
   python src/download_data.py
   ```

3. Build the labeled data, train and evaluate, and make the charts:

   ```bash
   python src/prepare.py
   python src/train_evaluate.py
   python src/make_figures.py
   ```

   `train_evaluate.py` takes about 2 minutes on a laptop. Results are
   deterministic (fixed random seeds).

4. Run the tests:

   ```bash
   python -m pytest tests
   ```

5. Rebuild the webpage's in-browser launch checker (optional; the
   exported model is already committed):

   ```bash
   python src/export_web_model.py
   ```

   This writes `docs/model/text_model.json` (the text model's vocabulary,
   word weights and scaling) and `data/processed/web_check.json`, 300 2024
   launches with their Python scores. `docs/checker.js` repeats the text
   model's steps in JavaScript; on those 300 launches its probabilities
   matched Python to within 0.000001. To view the page locally, run
   `python -m http.server` inside `docs/` and open http://localhost:8000.

6. Try the command-line launch checker:

   ```bash
   python src/predict.py --name "RecipeBox" --tagline "Notion for your recipes" --description "Save, organize and share recipes from any website in one click. Free for individuals, built for families." --topics "productivity,food-drink" --launch "2026-12-15 00:01"
   ```

## Where each webpage number comes from

| Webpage item | Source |
|---|---|
| Launch counts and hit rates by period | `outputs/data_summary.csv` (printed by `prepare.py`) |
| Per-launch 2024 scores (not committed; rebuilt by `train_evaluate.py`) | `outputs/test_predictions.csv` |
| Model comparison table and chart (picks that were hits, hits in top 10, PR-AUC, ROC-AUC, 95% intervals) | `outputs/model_comparison.csv`, `docs/figures/model_comparison.png` |
| Settings tried on the validation period | `outputs/tuning.csv` |
| Hit rate by tenth of model score (15% top tenth) | `outputs/hit_rate_by_decile.csv`, `docs/figures/deciles.png` |
| Words linked to hits and flops | `outputs/word_weights.csv`, `docs/figures/words.png` |
| Biggest misses and false alarms | `outputs/biggest_misses.csv`, `outputs/false_alarms.csv` |
| Accuracy by main topic (AI 0.75, education 0.85) | `outputs/accuracy_by_topic.csv` |
| Drift check 2025-2026 | `outputs/drift.csv`, `docs/figures/drift.png` |
| Launch checker examples | `src/predict.py` with the inputs in step 6 (and the "Acme Solutions" example on the page) |
| Interactive launch checker | `docs/checker.js` with `docs/model/text_model.json` (text model only; from `src/export_web_model.py`) |
| "Every top-5 launch was featured", "Ukraine" word check | Quick checks on `data/processed/launches.pkl`; the featured flag is excluded from all model inputs |

## Definitions and analytical choices

- **Hit (the label):** a launch is a hit if it had one of the 5 highest
  upvote counts among launches on the same Pacific-time day. Ties are
  broken by earlier launch time. Days with fewer than 20 launches are
  dropped (one day). Launch times are stored in UTC in the raw file and
  converted to Pacific time, Product Hunt's day boundary.
- **Inputs:** name, tagline, description, topics, launch weekday and hour,
  and listing length. Upvotes, comments, reviews and the editor "featured"
  flag are known only after launch and are never used as inputs (a test
  checks this).
- **Time split:** train on Jan 2021 - Jun 2023, choose settings and the
  final model on Jul - Dec 2023, test once on 2024. 2025 - Jun 2026 is used
  only for a drift check, because Product Hunt changed how it features
  launches and daily volume grew about fivefold.
- **Baselines:** (1) popular topics: each topic's smoothed historical hit
  rate; (2) launch playbook: one point each for launching at 12:01 am
  Pacific, launching on a weekend and having a description of 200+
  characters.
- **Models:** gradient boosting (scikit-learn `HistGradientBoostingClassifier`)
  on topics and timing; logistic regression on TF-IDF word and two-word
  weights plus timing; and a combined model that blends the two with
  weights fit on the validation period. The final model was chosen by
  validation PR-AUC.
- **Metrics:** share of each day's top-5 picks that were real hits;
  share of real hits in the model's daily top 10; PR-AUC; ROC-AUC. 95%
  intervals resample whole days 500 times.

## Data

"Product Hunt launches" by Mathis Van Eetvelde,
https://www.kaggle.com/datasets/mathisco01/product-hunt-launches, collected
through Product Hunt's official API: 520,038 launches from November 2013 to
June 2026. The dataset's license is listed as unknown and its description
says Product Hunt's terms apply, so the data is not included in this
repository; `src/download_data.py` fetches it.

## Limitations

- Predicts popularity on one platform for one day, not business success.
- Vote counts are final counts as of collection (2026), not end-of-day
  counts; Product Hunt's own daily ranking is not in the data.
- No information on makers, their audience, images or videos.
- Word weights are patterns, not causes; some reflect a moment in time.
- Accuracy falls as the platform changes (see the drift check), so the
  model needs retraining on recent launches.
