# The World's Best Cookie — Project Workflow

*Learning machine learning by baking · Atharv & Claude · v1.1 · Dec 2026 (redefined: Kaggle CSV only, ML-focused)*

## How we work

Every phase runs the same loop: **Learn → Build → Review**. You study the concept only as deep as this project uses it, write the code yourself, and Claude reviews, explains mistakes and suggests the next step. Details per lecture live in the course handout.

Golden rules:

- The original CSV is never edited. Every change is a script or notebook cell that can be re-run.
- Every phase ends with a checkpoint: a working output plus one paragraph in `reports/findings.md`.
- Small first. Get the pipeline working on 50 recipes before running on all 6,370.

## The dataset

`items_2.csv`: 6,370 Allrecipes cookie recipes, 9 columns: `calories, cook, directions, ingredients, name, prep, rating, ready in, url`.

- Ingredients include quantities ("1 ½ cups all-purpose flour"), so grams and baker's % are possible.
- Bake temperature and time sit inside the `directions` text.
- No review counts; 726 ratings are missing.

## Defining "best"

- **Best = highest `rating` in the dataset**, confirmed by a real taste test at the end.
- Caveat: a rating is one pre-computed number from an unknown number of reviews, and it reflects taste, effort and audience, not only the recipe. The models learn what *highly rated* looks like; the blind taste test is the real judge.
- **Core goal:** pick the best existing recipe using ML + data. **Optional stretch:** design a new recipe with Optuna.

## Colour legend

| Colour | Phase | Core question | ML concepts |
| --- | --- | --- | --- |
| 🟦 | 0 · Foundation | Is my toolkit ready? | none |
| 🟩 | 1 · Load & Understand | What exactly is in the CSV? | pandas basics |
| 🟨 | 2 · Clean & Parse | How does messy text become numbers? | regex, feature creation |
| 🟧 | 3 · Explore | What do top-rated cookies have in common? | statistics, correlation |
| 🟥 | 4 · Regression | Can we predict the rating? | train/test, baseline, CV, linear, forests, boosting |
| 🟪 | 5 · Classification | Can we spot a top-rated cookie? | logistic regression, precision/recall, ROC-AUC |
| 🟫 | 6 · Clustering | What families of cookies exist? | K-Means, PCA |
| ⬜ | 7 · Text features | Do the directions add information? | TF-IDF |
| ⬛ | 8 · Explain & Tune | Why does the model say that? | SHAP, hyperparameter tuning |
| 🍪 | 9 · Pick & Bake | Which cookie wins in real life? | out-of-fold predictions, experiments |

## Workflow at a glance

Linear flow with one feedback loop: taste-test results from Phase 9 can be added back as new data.

```mermaid
flowchart TD
    P0["🟦 0 · Foundation"] --> P1["🟩 1 · Load & Understand"]
    P1 --> P2["🟨 2 · Clean & Parse"]
    P2 --> P3["🟧 3 · Explore"]
    P3 --> P4["🟥 4 · Regression"]
    P4 --> P5["🟪 5 · Classification"]
    P5 --> P6["🟫 6 · Clustering"]
    P6 --> P7["⬜ 7 · Text features"]
    P7 --> P8["⬛ 8 · Explain & Tune"]
    P8 --> P9["🍪 9 · Pick & Bake"]
    P9 -. "taste scores as new data" .-> P4
    P9 -.-> S["⭐ Stretch: design a new recipe"]
    style P0 fill:#3b82f6,color:#fff
    style P1 fill:#22c55e,color:#fff
    style P2 fill:#eab308,color:#000
    style P3 fill:#f97316,color:#fff
    style P4 fill:#ef4444,color:#fff
    style P5 fill:#a855f7,color:#fff
    style P6 fill:#92400e,color:#fff
    style P7 fill:#e5e7eb,color:#000
    style P8 fill:#1f2937,color:#fff
    style P9 fill:#f59e0b,color:#000
    style S fill:#fff,stroke:#999,stroke-dasharray: 5 5,color:#000
```

## 🟦 Phase 0 · Foundation  ✅ done

**Goal:** a reproducible workspace. **Learned:** venv, Git basics, Jupyter, Python refresher.
**Done when:** `git log` shows your first commit and a notebook imports pandas.

## 🟩 Phase 1 · Load & Understand  🔄 in progress

**Goal:** know the data before touching it.
**Learn:** `pd.read_csv`, `info`, `describe`, `isna`, `value_counts`, dtypes.
**Build:** `notebooks/01_load.ipynb` with a column → type → problem → planned fix table.
**Done when:** you can describe all 9 columns and their missing values.

## 🟨 Phase 2 · Clean & Parse

**Goal:** turn text into a clean numeric table. This is the hardest phase and decides model quality.
**Learn:** pandas cleaning, regex, splitting the ingredient string (commas inside items), fractions and unicode (½), unit → gram conversion, baker's %, extracting bake temp/time from `directions`, parsing "15 mins"/"1 hr", outliers, basic tests.
**Build:** `src/pipeline/` scripts producing `data/processed/cookies_clean.csv`.
**Done when:** ≥ 90% of ingredient lines parse, every dropped row has a reason, parser tests pass.

## 🟧 Phase 3 · Explore

**Goal:** understand patterns before modelling.
**Learn:** groupby, descriptive stats, distributions, correlation vs causation, matplotlib/seaborn.
**Build:** `notebooks/03_eda.ipynb` and 5-10 findings in `reports/findings.md` (each with a chart and a caveat).

## 🟥 Phase 4 · Regression

**Goal:** predict `rating` from the recipe formula.
**Learn:** features vs target, feature engineering (ratios), train/test split, baseline, linear regression, MAE/RMSE/R², overfitting, cross-validation, random forest, XGBoost, data leakage.
**Done when:** a model beats the "always predict the mean" baseline, and you can explain why R² is modest.

## 🟪 Phase 5 · Classification

**Goal:** predict "top-rated" (top 25%) vs the rest.
**Learn:** turning a number into a label, class imbalance, logistic regression, confusion matrix, precision/recall/F1, ROC-AUC, stratified splits.
**Done when:** the classifier beats the "always predict not-top" baseline and you can justify your metric.

## 🟫 Phase 6 · Clustering

**Goal:** discover cookie families without labels.
**Learn:** unsupervised learning, scaling, K-Means, elbow/silhouette, PCA, interpreting clusters.
**Done when:** 4-6 named families, each with size, traits and average rating.

## ⬜ Phase 7 · Text features

**Goal:** test whether `directions` text helps.
**Learn:** TF-IDF, sparse matrices, combining text and numeric features without leakage.
**Done when:** a table of CV scores with and without text, plus a verdict.

## ⬛ Phase 8 · Explain & Tune

**Goal:** understand and improve the final model.
**Learn:** SHAP, RandomizedSearchCV, Optuna, comparing models, evaluating on the test set once.
**Done when:** tuned model chosen, SHAP story written in plain words, one results table across all models.

## 🍪 Phase 9 · Pick & Bake

**Goal:** choose the best recipe and test it against reality.
**Learn:** out-of-fold predictions, experiment design (control, blinding), rubrics, Wilcoxon/t-test, small-sample honesty.
**Build:** shortlist of 3 candidates (different clusters) + 1 control; verify their parsed grams against the recipe pages; bake; blind test with 5+ tasters; log in `bake_lab/`.
**Done when:** you can say, with data, which cookie won and how confident you are.

## ⭐ Stretch · Design a new recipe (optional)

Objective and constraints, safe ranges from data percentiles, random search, Optuna, nearest-neighbour sanity check, % → grams.

## Data model

No database needed: tables live as CSV files in `data/processed/`. Entities and how they link:

```mermaid
erDiagram
    RECIPE ||--|{ INGREDIENT_LINE : contains
    RECIPE ||--|| FEATURES : "described by"
    RECIPE ||--o{ CANDIDATE : "picked as"
    MODEL_RUN ||--o{ CANDIDATE : shortlists
    CANDIDATE ||--o{ BAKE_TRIAL : "baked in"
    BAKE_TRIAL ||--o{ TASTE_SCORE : collects

    RECIPE {
        int recipe_id PK
        string name
        string url
        float rating
        int calories
        int prep_min
        int cook_min
        int ready_min
        int bake_temp_f
        int bake_min
        string directions
        string ingredients_raw
    }
    INGREDIENT_LINE {
        int line_id PK
        int recipe_id FK
        string raw_text
        float qty
        string unit
        string name
        float grams
        float bakers_pct
    }
    FEATURES {
        int recipe_id PK, FK
        float fat_flour
        float sugar_flour
        float brown_share
        float egg_flour
        float leavening_flour
        int cluster_id
        bool is_top
    }
    MODEL_RUN {
        int run_id PK
        string task
        string algorithm
        string params
        float cv_score
        datetime created_at
    }
    CANDIDATE {
        int candidate_id PK
        int recipe_id FK
        int run_id FK
        bool is_control
        float predicted_rating
    }
    BAKE_TRIAL {
        int trial_id PK
        int candidate_id FK
        date baked_on
        string notes
    }
    TASTE_SCORE {
        int score_id PK
        int trial_id FK
        string taster
        int texture
        int flavour
        int overall
    }
```

Tables by phase: 🟨 RECIPE, INGREDIENT_LINE · 🟥🟪🟫⬛ FEATURES, MODEL_RUN · 🍪 CANDIDATE, BAKE_TRIAL, TASTE_SCORE.

## Folder architecture

```
best-cookie/
├── README.md
├── requirements.txt
├── .gitignore              # excludes data/external, models/
├── data/
│   ├── external/           # 🟩 items_2.csv, never edited
│   └── processed/          # 🟨 cookies_clean.csv, ingredient_lines.csv, features.csv
├── notebooks/              # exploration; final code goes in src/
│   ├── 01_load.ipynb
│   ├── 02_clean.ipynb
│   ├── 03_eda.ipynb
│   ├── 04_regression.ipynb
│   ├── 05_classification.ipynb
│   ├── 06_clustering.ipynb
│   ├── 07_text.ipynb
│   ├── 08_explain_tune.ipynb
│   └── 09_pick.ipynb
├── src/
│   ├── pipeline/           # 🟨 split_ingredients.py, parse_ingredients.py, units.py, times.py
│   ├── features/           # 🟥 build_features.py
│   └── models/             # 🟥🟪🟫⬛ train.py, evaluate.py, explain.py
├── models/                 # saved trained models
├── reports/
│   ├── figures/            # 🟧 EDA and SHAP charts
│   ├── model_runs.csv      # one row per training run
│   └── findings.md         # one entry per phase
├── bake_lab/               # 🍪 candidates, trials.csv, taste_scores.csv, photos/
└── tests/                  # parser and unit-conversion tests
```

## Tool stack

| Area | Tools |
| --- | --- |
| Language & env | Python 3.11+, venv, Git, VS Code, Jupyter |
| Data | pandas, NumPy, regex (`re`), `fractions` |
| Visualisation | matplotlib, seaborn |
| ML | scikit-learn, XGBoost/LightGBM, SHAP |
| Tuning | RandomizedSearchCV, Optuna |
| Stats | SciPy |

## Risks to watch

- **Noisy target:** one pre-computed rating, no review counts, 726 missing. Expect modest R²; the taste test is the real judge.
- **Ingredient parsing errors:** silently wrong grams poison everything downstream. Hand-check 50 lines first, and verify the final candidates against their recipe pages.
- **Small-ish data, big model:** use a baseline and cross-validation to stay honest.
- **Leakage:** never fit scalers, vectorizers or clusters on test data, and never use rating-derived features.
- **Parked for an advanced version:** web scraping, HTTP, SQL database, Bayesian rating (needs review counts).

## Next step

Finish Phase 1: load `items_2.csv`, run the first-look checks, and write the column table.
