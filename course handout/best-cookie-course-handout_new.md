# Course Handout: The World's Best Cookie
*Learn machine learning by building it. Atharv · v1.1 · Dec 2026 (redefined: Kaggle CSV only, ML-focused, no scraping)*

**Dataset:** `items_2.csv`, 6,370 Allrecipes cookie recipes, 9 columns: `calories, cook, directions, ingredients, name, prep, rating, ready in, url`. Ingredients include quantities. No review counts. 726 ratings missing.

**Project goal:** learn core ML (regression, classification, clustering, text features, explainability, tuning) by finding the best cookie recipe in this data, then baking it.

---

## 0. How to use this handout

**The loop, for every lecture:**
1. **Learn:** study the topic (YouTube/textbook, search keywords given below) only to the stated depth.
2. **Self-check:** tick the "Can explain / Can write / Can debug" boxes honestly. An unticked box = go back and study.
3. **Implement:** do the mini-task inside the project, from scratch, in your own code.
4. **Review:** paste code/errors to Claude. Claude reviews, never writes it for you.
5. **Log:** one line in `reports/findings.md` ("what I learned / what broke").

**Depth scale (used everywhere):**

| Level | Meaning | Test |
| --- | --- | --- |
| D1 Aware | Know it exists and what it's for | Can explain in one sentence |
| D2 Guided | Can use it with docs open | Can adapt an example |
| D3 Fluent | Can write it from memory for this project | Can write it without searching |
| D4 Deep | Understand why it works (intuition/maths) | Can explain it to someone else |

**Stuck rule:** 15 minutes alone (read the error, search it), then ask Claude with: what you tried, the code, the full error.

---

---

## 1. Phase planning

Pace is a suggestion; the checkpoint matters more than the date.

| Phase | Name | Goal | Deliverable (checkpoint) | Pace | Status |
| --- | --- | --- | --- | --- | --- |
| 🟦 0 | Foundation | Workspace + Python refresher | Git repo, venv, folders, notebook runs | 2-4 days | ✅ Done |
| 🟩 1 | Load & Understand | Load the CSV and know every column | Written column-by-column data notes | 1-3 days | 🔄 In progress |
| 🟨 2 | Clean & Parse | Text → numbers | `data/processed/cookies_clean.csv` (grams, baker's %, bake temp/time, rating) | 2-3 weeks | ⏳ |
| 🟧 3 | Explore | Understand patterns | `findings.md` with 5-10 charts | ~1 week | ⏳ |
| 🟥 4 | Regression | Predict rating | Model beats the baseline | 2 weeks | ⏳ |
| 🟪 5 | Classification | Top-rated vs the rest | Classifier beats the baseline (F1/ROC-AUC) | 1 week | ⏳ |
| 🟫 6 | Clustering | Find cookie "families" | 4-6 labelled families + average rating each | 1 week | ⏳ |
| ⬜ 7 | Text features | Use directions with TF-IDF | Does text improve the model? (yes/no, with numbers) | 1 week | ⏳ |
| ⬛ 8 | Explain & Tune | Open the black box, tune it | SHAP story + tuned final model | 1-2 weeks | ⏳ |
| 🍪 9 | Pick & Bake | Choose the best recipe, test it | 3 candidates + 1 control, blind-test verdict | 1-2 weeks | ⏳ |
| ⭐ | Stretch (optional) | Design a *new* recipe with Optuna | Candidate recipe inside safe ranges | later | ⏳ |

**Parked for an advanced version:** web scraping, HTTP, SQLite/SQL database, Bayesian rating (needs review counts).

---

## 2. Content planning (lecture plan)

Each lecture = one study session + one mini-task. Detailed checklists are in Section 4.

### 🟦 Phase 0 · Foundation
| # | Lecture | Sub-parts | Depth | Search keywords |
| --- | --- | --- | --- | --- |
| 0.1 | Terminal basics | cd, ls/dir, mkdir, paths | D3 | "command line basics for beginners" |
| 0.2 | Python refresher | types, lists, dicts, loops, functions, f-strings, comprehensions, exceptions, file I/O, pathlib | D3 | "python for beginners full course" |
| 0.3 | Virtual envs & pip | venv, activate, pip install, requirements.txt | D3 | "python venv tutorial" |
| 0.4 | Git basics | init, status, add, commit, log, .gitignore | D3 | "git for beginners" |
| 0.5 | Jupyter | cells, kernel, markdown cells, notebook vs script | D3 | "jupyter notebook tutorial" |

### 🟩 Phase 1 · Load & Understand
| # | Lecture | Sub-parts | Depth | Search keywords |
| --- | --- | --- | --- | --- |
| 1.1 | Load a CSV with pandas | read_csv, paths (`../data/external/`), encoding | D3 | "pandas read_csv tutorial" |
| 1.2 | First look | shape, info, head, describe, isna, value_counts | D3 | "pandas data inspection" |
| 1.3 | Column types & messy text columns | durations as text, lists as strings, missing values | D3 | "pandas dtypes" |
| 1.4 | Protecting big data in Git | .gitignore, read-only raw data | D2 | "gitignore explained" |

### 🟨 Phase 2 · Clean & Parse
| # | Lecture | Sub-parts | Depth | Search keywords |
| --- | --- | --- | --- | --- |
| 2.1 | pandas fundamentals | select, filter, new columns, sort, apply | D3 | "pandas tutorial for beginners" |
| 2.2 | Missing data & duplicates | isna, fillna, dropna, drop_duplicates | D3 | "pandas missing data" |
| 2.3 | Strings & regex | `.str` methods, `re`, groups | D3 | "python regex tutorial" |
| 2.4 | Splitting the ingredients string | commas inside items, lookahead split | D3 | "regex lookahead" |
| 2.5 | Parsing ingredient lines | fractions, unicode ½, units, no-unit items | D3 | (your own build) |
| 2.6 | Unit normalisation | cups/tbsp/tsp → grams via densities | D3 | "cooking measurements grams per cup flour" |
| 2.7 | Baker's percentage | grams ÷ flour grams × 100 | D3 | "baker's percentage explained" |
| 2.8 | Time & temperature from text | "15 mins", "1 hr", "350 degrees F", "bake 10 to 15 minutes" | D3 | "python regex extract numbers" |
| 2.9 | Outliers & sanity checks | IQR rule, domain limits | D3 | "outlier detection IQR pandas" |
| 2.10 | Pipelines & tests | functions → scripts, pytest | D2 | "pytest tutorial for beginners" |

### 🟧 Phase 3 · Explore
| # | Lecture | Sub-parts | Depth | Search keywords |
| --- | --- | --- | --- | --- |
| 3.1 | pandas analysis | groupby, merge, pivot_table, qcut | D3 | "pandas groupby tutorial" |
| 3.2 | Descriptive statistics | mean, median, std, quantiles, skew | D4 | "descriptive statistics for data science" |
| 3.3 | Distributions | histogram, normal, skewed, outliers | D3 | "data distributions explained" |
| 3.4 | Correlation | Pearson vs Spearman, correlation ≠ causation, confounders | D4 | "correlation vs causation" |
| 3.5 | Visualisation | matplotlib basics, seaborn plots, choosing chart types | D3 | "seaborn tutorial" |
| 3.6 | Writing findings | claim + chart + caveat | D3 | "exploratory data analysis workflow" |

### 🟥 Phase 4 · Regression
| # | Lecture | Sub-parts | Depth | Search keywords |
| --- | --- | --- | --- | --- |
| 4.1 | ML framing | supervised learning, features, target | D4 | "machine learning basics regression" |
| 4.2 | Feature engineering | ratios, flags, missing-value flags | D3 | "feature engineering tutorial" |
| 4.3 | Train/test split & baseline | split, random_state, DummyRegressor | D4 | "train test split scikit-learn" |
| 4.4 | Linear regression | fit, coefficients | D4 | "linear regression explained" |
| 4.5 | Metrics | MAE, RMSE, R² | D4 | "regression metrics MAE RMSE R2" |
| 4.6 | Overfitting & cross-validation | bias/variance, k-fold | D4 | "cross validation explained" |
| 4.7 | Tree models | decision tree, random forest, gradient boosting | D3 / D2 maths | "random forest explained" |
| 4.8 | Leakage & pipelines | leakage types, sklearn Pipeline | D3 | "data leakage machine learning" |
| 4.9 | Saving & logging runs | joblib, runs CSV | D3 | "joblib save model" |

### 🟪 Phase 5 · Classification
| # | Lecture | Sub-parts | Depth | Search keywords |
| --- | --- | --- | --- | --- |
| 5.1 | From regression to classification | defining a "top-rated" label, class imbalance | D4 | "classification vs regression" |
| 5.2 | Logistic regression | sigmoid intuition, probabilities, threshold | D3 | "logistic regression explained" |
| 5.3 | Classification metrics | confusion matrix, precision, recall, F1, ROC-AUC | D4 | "precision recall explained" |
| 5.4 | Imbalance handling | stratified split, class_weight | D3 | "imbalanced classification scikit-learn" |
| 5.5 | Tree classifiers | RandomForestClassifier, predict_proba | D3 | "random forest classifier" |

### 🟫 Phase 6 · Clustering
| # | Lecture | Sub-parts | Depth | Search keywords |
| --- | --- | --- | --- | --- |
| 6.1 | Unsupervised learning idea | no target, finding structure | D4 | "unsupervised learning explained" |
| 6.2 | Scaling | why distance-based methods need StandardScaler | D4 | "feature scaling standardization" |
| 6.3 | K-Means & choosing k | inertia/elbow, silhouette score | D3 | "kmeans clustering explained" |
| 6.4 | PCA | 2D view of many features | D3 | "PCA explained simply" |
| 6.5 | Interpreting clusters | per-cluster averages, naming families | D3 | (your own build) |

### ⬜ Phase 7 · Text features
| # | Lecture | Sub-parts | Depth | Search keywords |
| --- | --- | --- | --- | --- |
| 7.1 | Text → numbers | bag of words, TF-IDF intuition | D3 | "tf-idf explained" |
| 7.2 | TfidfVectorizer | stop words, min_df, sparse matrices | D3 | "tfidfvectorizer scikit-learn" |
| 7.3 | Combining text + numeric features | hstack, ColumnTransformer, no leakage | D3 | "sklearn columntransformer" |
| 7.4 | Interpreting words | words linked to high ratings | D3 | (your own build) |
| 7.5 | Did text help? | compare CV scores with/without | D4 | "model comparison cross validation" |

### ⬛ Phase 8 · Explain & Tune
| # | Lecture | Sub-parts | Depth | Search keywords |
| --- | --- | --- | --- | --- |
| 8.1 | Feature importance & SHAP | summary/beeswarm, direction and size | D3 | "shap values explained" |
| 8.2 | Hyperparameter tuning | RandomizedSearchCV, Optuna | D3 | "optuna tutorial", "randomized search cv" |
| 8.3 | Compare & choose | results table across all models | D3 | "model selection machine learning" |
| 8.4 | Honest final evaluation | touch the test set once, realistic expectations | D4 | "test set vs validation set" |

### 🍪 Phase 9 · Pick & Bake
| # | Lecture | Sub-parts | Depth | Search keywords |
| --- | --- | --- | --- | --- |
| 9.1 | Pick the shortlist | out-of-fold predictions, rating + prediction + variety | D3 | "cross_val_predict" |
| 9.2 | Sanity-check the winners | verify parsed grams by hand against the recipe page | D3 | (your own build) |
| 9.3 | Experiment design | control, randomisation, blinding | D4 | "experimental design basics" |
| 9.4 | Scoring rubric & logging | texture/flavour/overall in CSV | D3 | (your own build) |
| 9.5 | Hypothesis testing | p-value meaning, Wilcoxon / t-test | D3 | "hypothesis testing explained" |
| 9.6 | Small-sample honesty | effect size, limits | D4 | "small sample size statistics" |
| 9.7 | Close the loop | add bake results, compare vs predictions | D3 | (your own build) |

### ⭐ Stretch · Design a new recipe (optional, after Phase 9)
Objective/constraints, safe ranges, random search, Optuna, nearest-neighbour sanity check, % → grams. Checklists in Section 4 (items S.1 to S.6).

---

## 3. Syllabus scope (what to study, what to skip)

| Phase | Study this | Skip for now |
| --- | --- | --- |
| 🟦 0 | Terminal, Python core, venv, Git basics, Jupyter | Docker, Conda, branching strategies |
| 🟩 1 | `read_csv`, inspecting a DataFrame, dtypes | Scraping, HTTP, APIs, databases |
| 🟨 2 | pandas core, regex, fractions/units, baker's %, pytest basics | SQL/SQLite, NLP libraries, Spark |
| 🟧 3 | descriptive stats, correlation, matplotlib/seaborn | Dashboards, advanced statistics |
| 🟥 4 | regression, train/test, CV, linear/RF/XGBoost | Deep learning, MLOps |
| 🟪 5 | logistic regression, confusion matrix, precision/recall/F1/ROC-AUC | Multi-class, SVMs |
| 🟫 6 | K-Means, silhouette, PCA | DBSCAN, hierarchical clustering |
| ⬜ 7 | TF-IDF, sparse matrices | Word embeddings, transformers |
| ⬛ 8 | SHAP, RandomizedSearchCV, Optuna | Advanced tuning theory |
| 🍪 9 | out-of-fold predictions, experiment design, Wilcoxon/t-test | Bayesian A/B testing, ANOVA |

**Maths needed:** averages, percentages, ratios, basic algebra, reading a graph. No calculus required.

---

## 4. Detailed checklists

Template per item: **Aim** (why this project needs it) · **Depth** · tick-boxes · **How** (example on toy data, not your solution) · **Mini-task** (do this in the project).

---

---

# 🟦 PHASE 0 · FOUNDATION

### 0.1 Terminal basics
**Aim:** run every tool in the project. **Depth:** D3
- [ ] Can explain: absolute vs relative path
- [ ] Can write: `cd`, `cd ..`, `ls` (Mac/Linux) / `dir` (Windows), `mkdir`, `pwd`
- [ ] Can debug: "command not found" (wrong folder? venv not active? not installed?)

**How:**
```bash
mkdir best-cookie && cd best-cookie
mkdir -p data/raw data/processed   # -p creates nested folders (Mac/Linux; on Windows PowerShell: mkdir data\raw)
```
**Mini-task:** build the whole folder tree from the workflow doc using only the terminal.

### 0.2 Python refresher
**Aim:** every later phase is Python. **Depth:** D3
- [ ] Types: int, float, str, bool, None
- [ ] list, dict, tuple, set: create, index, add, loop
- [ ] `for`, `while`, `if/elif/else`
- [ ] Functions: parameters, defaults, `return`
- [ ] f-strings, string methods (`split`, `strip`, `lower`, `replace`)
- [ ] List/dict comprehensions
- [ ] `try/except`
- [ ] Reading/writing files, `pathlib.Path`
- [ ] Imports and installing libraries

**How:**
```python
recipe = {"title": "Choc chip", "ratings": [5, 4, 5]}
avg = sum(recipe["ratings"]) / len(recipe["ratings"])
print(f"{recipe['title']}: {avg:.2f}")

squares = [x**2 for x in range(5)]                 # list comprehension
lens = {w: len(w) for w in ["flour", "sugar"]}     # dict comprehension

try:
    int("abc")
except ValueError as e:
    print("bad value:", e)

from pathlib import Path
Path("data/raw/test.txt").write_text("hello", encoding="utf-8")
print(Path("data/raw/test.txt").read_text(encoding="utf-8"))
```
**Mini-task:** write a function `average(list_of_numbers)` that returns `None` for an empty list. Test it on 3 inputs.

### 0.3 Virtual environments & pip
**Aim:** reproducible installs. **Depth:** D3
- [ ] Can explain: why a venv exists
- [ ] Can write: create, activate, deactivate, `pip install`, `pip freeze > requirements.txt`, `pip install -r requirements.txt`
- [ ] Can debug: "ModuleNotFoundError" (wrong interpreter/kernel?)

**How:**
```bash
python -m venv .venv
.venv\Scripts\activate          # Windows;  Mac/Linux: source .venv/bin/activate
pip install pandas
pip freeze > requirements.txt
```
**Mini-task:** delete `.venv`, recreate it from `requirements.txt`, confirm pandas imports.

### 0.4 Git basics
**Aim:** history + safety net. **Depth:** D3
- [ ] Can explain: working folder vs staged vs committed
- [ ] Can write: `git init`, `git status`, `git add .`, `git commit -m "..."`, `git log --oneline`
- [ ] Can explain what `.gitignore` does and why raw data/venv are ignored
- [ ] Can undo: `git restore <file>` (discard uncommitted change)

**How:**
```bash
git status
git add notebooks/01_load.ipynb
git commit -m "Phase 1: load and inspect dataset"
git log --oneline
```
**Mini-task:** commit after finishing every lecture's mini-task, with a meaningful message.

### 0.5 Jupyter
**Aim:** explore interactively. **Depth:** D3
- [ ] Can explain: kernel, cell order problems (running cells out of order)
- [ ] Can write: code vs markdown cells, restart & run all
- [ ] Can explain: when to move code from notebook into `src/*.py`

**Rule:** if you'll run it again or another file needs it → `.py`. If you're exploring or plotting → notebook.
**Mini-task:** make a notebook with a markdown title, one code cell, and run "Restart & Run All" successfully.

---

# 🟩 PHASE 1 · LOAD & UNDERSTAND

**Phase checkpoint:** you can describe every column of `items_2.csv`, its type, how many values are missing, and what cleaning it will need.

### 1.1 Load a CSV with pandas
**Aim:** get the data into Python. **Depth:** D3
- [ ] Can write: `pd.read_csv(path)`
- [ ] Can explain: relative paths (`../data/external/items_2.csv` from `notebooks/`)
- [ ] Can debug: `FileNotFoundError` (check `Path.cwd()`)

**How:**
```python
import pandas as pd
df = pd.read_csv("../data/external/items_2.csv")
df.shape
```
**Mini-task:** load the file and print the shape (expect 6370 rows, 9 columns).
### 1.2 First look at the data
**Aim:** know what you have before touching it. **Depth:** D3
- [ ] Can write and read: `df.head()`, `df.info()`, `df.describe()`, `df.isna().sum()`, `df["col"].value_counts()`
- [ ] Can explain what each tells you

**How:**
```python
df.head(3)
df.info()
df["rating"].describe()
df.isna().sum()
df["name"].str.contains("chocolate chip", case=False, na=False).sum()
```
**Mini-task:** answer in a markdown cell: how many recipes, which columns have missing values, what's the rating range, how many chocolate chip recipes.
### 1.3 Column types & messy text columns
**Aim:** spot what needs cleaning. **Depth:** D3
- [ ] Can explain: `object` dtype means text, even if it looks like a number
- [ ] Notice: `prep`, `cook`, `ready in` are text ("15 mins", "1 hr"); `ingredients` is one comma-separated string with commas inside items ("½ cup margarine, softened"); `directions` is one long string; `rating` has 726 missing

**How:** `df.dtypes`, `df.iloc[0]`, `df["ingredients"][0]`.
**Mini-task:** write a table in a markdown cell: column → type → problem → planned fix.
### 1.4 Protect big data in Git
**Aim:** don't commit large files. **Depth:** D2
- [ ] Add `data/external/` to `.gitignore`; keep the original CSV untouched forever
- [ ] Write cleaned output to `data/processed/` instead

**Mini-task:** commit with message "Phase 1: load and inspect dataset".

**✅ Phase 1 done when:** the column table exists, you know the missing-value counts, and you've committed the notebook.


---

# 🟨 PHASE 2 · CLEAN & PARSE

**Phase checkpoint:** `data/processed/cookies_clean.csv` with one row per recipe: rating, grams and baker's % for key ingredients, bake temp/time, prep/cook/ready minutes. Parse success ≥ 90%.

### 2.1 pandas fundamentals
**Aim:** every table operation from here. **Depth:** D3
- [ ] Can explain: DataFrame vs Series, index
- [ ] Can write: `read_csv`, `read_json`, `to_csv`, `head`, `info`, `describe`, `shape`, `dtypes`
- [ ] Can select: `df["col"]`, `df[["a","b"]]`, `df.loc[rows, cols]`, `df.iloc[0:5]`
- [ ] Can filter: `df[df.rating > 4]`, multiple conditions with `&`/`|` and parentheses
- [ ] Can create/modify columns: `df["new"] = df["a"] / df["b"]`
- [ ] Can sort, rename, drop: `sort_values`, `rename`, `drop`
- [ ] Can use `apply` with a function

**How:**
```python
import pandas as pd
df = pd.DataFrame({"title": ["A", "B", "C"], "rating": [4.8, 4.2, None], "reviews": [100, 5, 40]})
df.info(); df.describe()
df[(df.rating > 4.5) & (df.reviews > 50)]
df.loc[df.reviews > 10, ["title", "rating"]]
df["score"] = df["rating"] * df["reviews"]
df.sort_values("rating", ascending=False)
df["title_len"] = df["title"].apply(len)
```
**Mini-task:** load your cookie dataset; report shape, dtypes, 5 highest-rated, and how many have rating missing.

### 2.2 Missing data & duplicates
**Aim:** trustworthy rows. **Depth:** D3
- [ ] Can find: `df.isna().sum()`
- [ ] Can choose: drop vs fill vs keep-as-NaN (and justify per column)
- [ ] Can write: `dropna(subset=[...])`, `fillna(value)`, `drop_duplicates(subset="url")`
- [ ] Can explain: why filling ratings with 0 is wrong

**How:**
```python
df.isna().sum()
df = df.dropna(subset=["rating"])                 # can't learn from unrated recipes
df["prep_min"] = df["prep_min"].fillna(df["prep_min"].median())
df = df.drop_duplicates(subset="url")
```
**Mini-task:** write a short "cleaning decisions" note in `findings.md` listing each column and what you did and why.

### 2.3 Strings & regex
**Aim:** parse ingredient text. **Depth:** D3
- [ ] Can write: `.str.lower()`, `.str.strip()`, `.str.contains()`, `.str.replace()`, `.str.extract()`
- [ ] Can read/write simple regex: `\d`, `+`, `*`, `?`, `.`, `[]`, `()`, named groups `(?P<name>...)`, `|`
- [ ] Can use: `re.match`, `re.search`, `re.findall`, `re.sub`
- [ ] Can test patterns on regex101.com

**How:**
```python
import re
line = "1 1/2 cups packed brown sugar"
m = re.match(r"(?P<qty>[\d\s/.]+)\s*(?P<unit>cups?|tbsp|tsp|oz|g)\s+(?P<name>.+)", line)
m.group("qty").strip(), m.group("unit"), m.group("name")
# -> ('1 1/2', 'cups', 'packed brown sugar')

df["is_choc_chip"] = df["title"].str.contains("chocolate chip", case=False, na=False)
```
**Mini-task:** write a regex that splits 10 different ingredient lines into qty/unit/name; list the lines it fails on.

### 2.4 Splitting the ingredients string
**Aim:** turn one string into one row per ingredient. **Depth:** D3
- [ ] Can explain: why `s.split(",")` breaks ("½ cup margarine, softened" is one item)
- [ ] Can write: a regex split that only cuts on a comma followed by a quantity (digit or unicode fraction)
- [ ] Can use: `df.explode()` to get one row per ingredient

**How (toy data, test it on real rows yourself):**
```python
import re
s = "2 cups flour, sifted, 1 cup sugar, ½ tsp salt"
re.split(r",\s*(?=[\d½¼¾⅓⅔⅛])", s)
# ['2 cups flour, sifted', '1 cup sugar', '½ tsp salt']   <- lookahead (?=...) checks what comes next without consuming it

df["ingredient_list"] = df["ingredients"].apply(lambda s: re.split(r",\s*(?=[\d½¼¾⅓⅔⅛])", s))
lines = df[["url", "ingredient_list"]].explode("ingredient_list")
```
**Mini-task:** split all recipes; print 20 random results and list items that look wrong (e.g. "salt, to taste" cases); fix your pattern.

### 2.5 Parsing ingredient lines (your main build of Phase 2)
**Aim:** turn text into numbers. **Depth:** D3
- [ ] Handle: mixed fractions ("1 1/2"), unicode fractions ("½"), decimals, ranges ("2-3"), no unit ("2 eggs"), parentheses ("(8 oz)"), "to taste"
- [ ] Can use `fractions.Fraction`
- [ ] Can keep unparsed lines in a separate "failed" list and measure parse success rate

**How:**
```python
from fractions import Fraction
UNICODE = {"½": "1/2", "¼": "1/4", "¾": "3/4", "⅓": "1/3", "⅔": "2/3"}

def qty_to_float(s):
    for k, v in UNICODE.items():
        s = s.replace(k, " " + v)
    return float(sum(Fraction(p) for p in s.split()))

qty_to_float("1 1/2")   # 1.5
qty_to_float("1½")      # 1.5
```
**Mini-task:** parse 200 ingredient lines; report % fully parsed; inspect 30 failures and improve the parser. Target 90%+.

### 2.6 Unit normalisation to grams
**Aim:** make recipes comparable. **Depth:** D3
- [ ] Know: weight units (g, oz, lb) convert directly; volume units (cup, tbsp, tsp) need **ingredient density**
- [ ] Can build: lookup dict `{ingredient: grams_per_cup}`
- [ ] Can handle: count items (eggs ≈ 50 g, chocolate chips by cup)
- [ ] Can flag: ingredients with no known conversion

**How:**
```python
G_PER_CUP = {"all-purpose flour": 125, "granulated sugar": 200, "brown sugar": 213,
             "butter": 227, "chocolate chips": 170}    # verify these against a baking chart you trust
VOL = {"cup": 1, "tbsp": 1/16, "tsp": 1/48}
def to_grams(qty, unit, name):
    if unit in ("g",): return qty
    if unit in VOL and name in G_PER_CUP:
        return qty * VOL[unit] * G_PER_CUP[name]
    return None                                         # unknown -> flag it
```
**Mini-task:** convert all parsed lines; print the 20 most common ingredients lacking a conversion and add them.

### 2.7 Baker's percentage
**Aim:** compare a 12-cookie and a 48-cookie recipe. **Depth:** D3
- [ ] Can explain: baker's % = ingredient grams ÷ flour grams × 100
- [ ] Can write: total flour per recipe (sum several flours), then divide with `groupby` + `transform`

**How:**
```python
flour = ri[ri.category == "flour"].groupby("recipe_id")["grams"].sum().rename("flour_g")
ri = ri.merge(flour, on="recipe_id")
ri["bakers_pct"] = ri["grams"] / ri["flour_g"] * 100
```
**Mini-task:** check that for most recipes sugar % falls in a believable range (e.g. 40-120%); investigate any outside it.

### 2.8 Time & temperature from text
**Aim:** pull numeric bake info out of text. **Depth:** D3
- [ ] Can write: a function turning "15 mins", "1 hr", "1 hr 30 mins" into minutes
- [ ] Can write: regex to find oven temperature and bake time in `directions`
- [ ] Can handle: not found → `None` (never guess)

**How (toy data):**
```python
import re
txt = "Preheat oven to 350 degrees F (175 degrees C). Bake for 10 to 15 minutes."
re.search(r"(\d{3}) degrees F", txt).group(1)            # '350'
m = re.search(r"[Bb]ake (?:for )?(\d+)(?: to (\d+))? minutes", txt)
m.groups()                                                 # ('10', '15')

def to_minutes(s):
    if not isinstance(s, str): return None
    h = re.search(r"(\d+)\s*hr", s); m = re.search(r"(\d+)\s*min", s)
    return (int(h.group(1)) * 60 if h else 0) + (int(m.group(1)) if m else 0)
```
**Mini-task:** add `bake_temp_f`, `bake_min` (use the midpoint of ranges), `prep_min`, `cook_min`, `ready_min`; report how many were found for each.

### 2.9 Outliers & sanity checks
**Aim:** catch parser mistakes. **Depth:** D3
- [ ] Can write: IQR rule; `df.describe()`; domain limits (e.g. bake temp 120-250 °C, bake time 5-30 min)
- [ ] Can explain: outlier ≠ always wrong (could be a real unusual recipe)

**How:**
```python
q1, q3 = df.sugar_g.quantile([.25, .75]); iqr = q3 - q1
mask = (df.sugar_g < q1 - 1.5*iqr) | (df.sugar_g > q3 + 1.5*iqr)
df[mask]            # inspect by eye before deleting
```
**Mini-task:** list suspicious rows per key column; decide keep/fix/drop with a reason.

### 2.10 Pipelines & tests
**Aim:** re-runnable, trustworthy code. **Depth:** D2
- [ ] Can move working notebook code into functions in `src/pipeline/*.py`
- [ ] Can write simple `assert` tests and run `pytest`

**How:**
```python
# tests/test_parser.py
from src.pipeline.parse_ingredients import qty_to_float
def test_mixed_fraction(): assert qty_to_float("1 1/2") == 1.5
def test_unicode():        assert qty_to_float("½") == 0.5
```
**Mini-task:** write 10 tests for your parser and unit conversion; run `pytest`.

**Note on missing ratings:** recipes with no rating can't be used for training. Keep them in a separate "unrated" table, since later you can predict their ratings with your model.

**✅ Phase 2 done when:** `cookies_clean.csv` exists, every dropped row has a reason, and parser tests pass.


---

# 🟧 PHASE 3 · EXPLORE

**Phase checkpoint:** `findings.md` with 5-10 observations, each with a chart and a caveat.

### 3.1 pandas analysis
**Depth:** D3
- [ ] Can write: `groupby().agg()`, `merge`, `pivot_table`, `value_counts`, `pd.qcut`/`pd.cut`
**How:**
```python
df.groupby("source")["rating"].agg(["mean", "count"])
df["sugar_bin"] = pd.qcut(df.sugar_pct, 4, labels=["low", "mid", "high", "very high"])
df.groupby("sugar_bin")["rating"].mean()
```
**Mini-task:** average rating by butter-% quartile.

### 3.2 Descriptive statistics
**Depth:** D4
- [ ] Can explain: mean vs median (and when they differ), standard deviation, quantiles, skew
- [ ] Can read `df.describe()` and spot oddities
**Mini-task:** for 5 key columns write one sentence on what the distribution looks like.

### 3.3 Distributions
**Depth:** D3
- [ ] Can explain: histogram bins, skewed vs symmetric, why ratings pile up near 5
**How:** `sns.histplot(df.rating, bins=20)`
**Mini-task:** plot the rating distribution and note how many ratings are missing.

### 3.4 Correlation & its traps
**Depth:** D4
- [ ] Can explain: Pearson (linear) vs Spearman (rank), range -1 to 1
- [ ] Can explain: correlation ≠ causation; confounders (e.g. popular recipes get more reviews)
- [ ] Can explain: why a correlation of 0.1 is weak even if it exists
**How:**
```python
df[num_cols].corr(method="spearman")
sns.heatmap(df[num_cols].corr(method="spearman"), annot=True, cmap="coolwarm", center=0)
```
**Mini-task:** list the 5 strongest correlations with `rating` and for each write one possible confounder.

### 3.5 Visualisation
**Depth:** D3
- [ ] Can choose: histogram (one variable), scatter (two numbers), box plot (number by category), bar (counts), heatmap (many pairs)
- [ ] Can label axes/titles and save figures
**How:**
```python
import matplotlib.pyplot as plt, seaborn as sns
sns.scatterplot(data=df, x="brown_sugar_ratio", y="rating", alpha=0.4)
plt.title("Brown-sugar share vs rating"); plt.xlabel("brown / total sugar"); plt.ylabel("Rating")
plt.savefig("reports/figures/brown_vs_rating.png", dpi=150, bbox_inches="tight")
```
**Mini-task:** one chart per question: butter:flour, brown:white sugar, chill time, bake temp, egg count.

### 3.6 Writing findings
**Depth:** D3
- [ ] Each finding = claim + chart + sample size + caveat
**Example format:** "Recipes with chilled dough score +0.08 higher (n=210 vs 640). Caveat: chilling recipes may also be more elaborate."

**✅ Phase 3 done when:** 5-10 findings are written, each with a figure file and a caveat.


---

# 🟥 PHASE 4 · REGRESSION

**Phase checkpoint:** a regression model beats the "always predict the mean" baseline on cross-validation and held-out data (MAE, R²). Expect modest R²: ratings are noisy, and that's a real finding.

### 4.1 ML framing
**Depth:** D4
- [ ] Can explain: features (X), target (y = `rating`), training vs prediction, regression vs classification
- [ ] Can explain: what a model *cannot* do (it learns patterns in data, not baking physics)
**Mini-task:** write down your X columns and y, and why each X is knowable before baking.

### 4.2 Feature engineering
**Depth:** D3
- [ ] Can build: ratios (fat:flour, sugar:flour, brown:white, egg:flour), flags (browned butter, chilled, uses cornstarch), numeric (bake temp/time)
- [ ] Can handle: missing values in features (median fill + a "was missing" flag)
- [ ] Know: tree models don't need scaling; linear models can benefit
**How:**
```python
X["sugar_flour"] = X.total_sugar_g / X.flour_g
X["brown_share"] = X.brown_sugar_g / X.total_sugar_g
X["chilled"] = X.steps_text.str.contains("chill|refrigerat", case=False).astype(int)
```

### 4.3 Split & baseline
**Depth:** D4
- [ ] Can explain: why we hold out a test set (honest estimate)
- [ ] Can write the split and a baseline model
**How:**
```python
from sklearn.model_selection import train_test_split
from sklearn.dummy import DummyRegressor
from sklearn.metrics import mean_absolute_error
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, random_state=42)
base = DummyRegressor(strategy="mean").fit(Xtr, ytr)
mean_absolute_error(yte, base.predict(Xte))       # the number to beat
```

### 4.4 Linear regression
**Depth:** D4
- [ ] Can explain: prediction = weighted sum of features; coefficients = effect per unit change, holding others constant
**How:**
```python
from sklearn.linear_model import LinearRegression
lr = LinearRegression().fit(Xtr, ytr)
dict(zip(X.columns, lr.coef_))
```
**Mini-task:** interpret 3 coefficients in plain words; note if any seems unrealistic.

### 4.5 Metrics
**Depth:** D4
- [ ] Can explain: MAE (average error in rating units), RMSE (punishes big errors), R² (share of variance explained; can be ≤ 0)
**How:** `mean_absolute_error`, `mean_squared_error(..., squared=False)` (or take `np.sqrt`), `r2_score`.
**Mini-task:** table of baseline vs linear on train and test.

### 4.6 Overfitting & cross-validation
**Depth:** D4
- [ ] Can explain: train score ≫ test score = overfitting
- [ ] Can write: k-fold CV and read mean ± std
**How:**
```python
from sklearn.model_selection import cross_val_score
scores = -cross_val_score(model, X, y, cv=5, scoring="neg_mean_absolute_error")
print(scores.mean(), scores.std())
```

### 4.7 Tree models
**Depth:** D3 (use) / D2 (maths)
- [ ] Can explain: a decision tree = a series of yes/no splits; a random forest = many trees averaged; gradient boosting = trees built in sequence fixing earlier errors
- [ ] Can write: `RandomForestRegressor`, `XGBRegressor`/`LGBMRegressor`
- [ ] Know the main knobs: `n_estimators`, `max_depth`, `learning_rate`, `min_samples_leaf`
**How:**
```python
from sklearn.ensemble import RandomForestRegressor
rf = RandomForestRegressor(n_estimators=300, max_depth=8, min_samples_leaf=5, random_state=42).fit(Xtr, ytr)
```
**Mini-task:** compare baseline, linear, RF, XGBoost with the same CV; keep the simplest model that's close to the best.

### 4.8 Leakage & pipelines
**Depth:** D3
- [ ] Can explain: leakage = test information sneaking into training (e.g. scaling on all data, or using a feature derived from the rating)
- [ ] Can write: `sklearn.pipeline.Pipeline` so preprocessing is fit on train only
**Check:** is any feature computed from rating or review count? If yes, remove it.

### 4.9 Saving & logging
**Depth:** D3
- [ ] Can write: `joblib.dump(model, "models/rf_v1.joblib")` / `load`
- [ ] Can log each run (algorithm, params, CV MAE) as a row in `reports/model_runs.csv`

**✅ Phase 4 done when:** model beats baseline, results are in the runs CSV, and you can explain why R² is what it is.


---

# 🟪 PHASE 5 · CLASSIFICATION

**Phase checkpoint:** a classifier that predicts "top-rated" and beats the "always predict not-top" baseline on F1 and ROC-AUC.

### 5.1 From regression to classification
**Aim:** same data, different question: "is this a top cookie?" **Depth:** D4
- [ ] Can explain: regression predicts a number, classification predicts a category
- [ ] Can define the label: top-rated = rating in the top 25% (your choice, written down and justified)
- [ ] Can explain: why accuracy lies when classes are imbalanced (75% not-top → 75% accuracy by always saying "no")

**How:** `y_cls = (df.rating >= df.rating.quantile(0.75)).astype(int)`
**Mini-task:** build `is_top`, check its balance with `value_counts(normalize=True)`.

### 5.2 Logistic regression
**Aim:** your first classifier. **Depth:** D3
- [ ] Can explain: outputs a probability between 0 and 1 (sigmoid squashes a weighted sum), then a threshold (0.5) makes it a class
- [ ] Can write: scale features with `StandardScaler`, fit `LogisticRegression`, `predict`, `predict_proba`

**How:**
```python
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
sc = StandardScaler().fit(Xtr)                      # fit on train only
clf = LogisticRegression(max_iter=1000).fit(sc.transform(Xtr), ytr)
clf.predict_proba(sc.transform(Xte))[:5]
```
**Mini-task:** print the 5 coefficients with the largest absolute value and interpret one in plain words.

### 5.3 Classification metrics
**Aim:** judge a classifier honestly. **Depth:** D4
- [ ] Can explain: confusion matrix (TP, FP, FN, TN), precision, recall, F1, ROC-AUC
- [ ] Can explain: when you'd prefer precision vs recall (for "best cookie" shortlists, which matters more?)

**How:**
```python
from sklearn.metrics import confusion_matrix, classification_report, roc_auc_score
pred = clf.predict(sc.transform(Xte))
print(confusion_matrix(yte, pred)); print(classification_report(yte, pred))
roc_auc_score(yte, clf.predict_proba(sc.transform(Xte))[:, 1])
```
**Mini-task:** compare against a `DummyClassifier(strategy="most_frequent")` baseline.

### 5.4 Class imbalance
**Aim:** don't let the majority class win. **Depth:** D3
- [ ] Can write: `train_test_split(..., stratify=y)`, `class_weight="balanced"`
- [ ] Can explain: why stratify keeps class ratios equal in train and test

**Mini-task:** rerun 5.2 with `class_weight="balanced"`; compare recall of the top class before and after.

### 5.5 Tree classifiers
**Aim:** a stronger model. **Depth:** D3
**How:**
```python
from sklearn.ensemble import RandomForestClassifier
rf = RandomForestClassifier(n_estimators=300, class_weight="balanced", random_state=42).fit(Xtr, ytr)
roc_auc_score(yte, rf.predict_proba(Xte)[:, 1])
```
**Mini-task:** table of baseline vs logistic vs random forest (F1, ROC-AUC) with cross-validation.

**✅ Phase 5 done when:** you can read your confusion matrix aloud and justify which metric you chose.


---

# 🟫 PHASE 6 · CLUSTERING

**Phase checkpoint:** 4-6 cookie "families" with names, sizes, key traits and average rating each.

### 6.1 Unsupervised learning
**Aim:** find structure without a target. **Depth:** D4
- [ ] Can explain: supervised (has labels) vs unsupervised (no labels); clustering groups similar rows
- [ ] Can explain: there's no "correct" answer, only useful or not useful groupings

### 6.2 Scaling
**Aim:** fair distances. **Depth:** D4
- [ ] Can explain: K-Means uses distance, so a feature in grams (hundreds) would drown a ratio (0-2) unless scaled
**How:** `Xs = StandardScaler().fit_transform(X)`
**Mini-task:** print the min/max of 3 features before and after scaling.

### 6.3 K-Means & choosing k
**Aim:** group recipes. **Depth:** D3
- [ ] Can explain: pick k centres, assign each point to the nearest, move centres, repeat
- [ ] Can use: inertia (elbow plot) and silhouette score to choose k

**How:**
```python
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
for k in range(2, 10):
    km = KMeans(n_clusters=k, n_init=10, random_state=42).fit(Xs)
    print(k, round(km.inertia_), round(silhouette_score(Xs, km.labels_), 3))
```
**Mini-task:** plot inertia vs k, pick a k and justify it in two sentences.

### 6.4 PCA for visualisation
**Aim:** see 15 features in 2D. **Depth:** D3
- [ ] Can explain: PCA finds the directions of greatest variation and projects onto them
- [ ] Can explain: PCA axes are mixtures of features, not original features

**How:**
```python
from sklearn.decomposition import PCA
pc = PCA(n_components=2).fit_transform(Xs)
plt.scatter(pc[:, 0], pc[:, 1], c=km.labels_, s=8)
```

### 6.5 Interpreting clusters
**Aim:** turn clusters into knowledge. **Depth:** D3
**How:**
```python
df["cluster"] = km.labels_
df.groupby("cluster")[["rating", "sugar_flour", "butter_flour", "egg_flour"]].mean()
df["cluster"].value_counts()
```
**Mini-task:** name each family ("chewy brown-sugar", "shortbread-style", ...) and say which family rates highest. Check a few recipe names per cluster to see if the names fit.

**✅ Phase 6 done when:** each cluster has a name, size, traits and average rating.


---

# ⬜ PHASE 7 · TEXT FEATURES

**Phase checkpoint:** a clear answer, with numbers, to "does adding the directions text improve rating prediction?"

### 7.1 Text → numbers
**Aim:** models only read numbers. **Depth:** D3
- [ ] Can explain: bag of words (count words), TF-IDF (down-weights words that appear everywhere like "the", "bake")

### 7.2 TfidfVectorizer
**Aim:** convert `directions` into features. **Depth:** D3
- [ ] Can write: vectorizer with `stop_words`, `min_df`, `max_features`
- [ ] Can explain: output is a sparse matrix (rows = recipes, columns = words)

**How:**
```python
from sklearn.feature_extraction.text import TfidfVectorizer
tfidf = TfidfVectorizer(stop_words="english", min_df=10, max_features=2000)
T = tfidf.fit_transform(df["directions"].fillna(""))
T.shape; tfidf.get_feature_names_out()[:20]
```

### 7.3 Combining text + numeric features
**Aim:** one model, both kinds of features. **Depth:** D3
- [ ] Can write: `scipy.sparse.hstack`, or `ColumnTransformer`
- [ ] Can explain leakage: fit the vectorizer on training rows only (use a Pipeline)

**How:**
```python
from scipy.sparse import hstack, csr_matrix
X_all = hstack([csr_matrix(X_num.values), T]).tocsr()
```

### 7.4 Interpreting words
**Aim:** learn which words go with high ratings. **Depth:** D3
**How:**
```python
from sklearn.linear_model import Ridge
r = Ridge(alpha=1.0).fit(T, y)
pd.Series(r.coef_, index=tfidf.get_feature_names_out()).sort_values()
```
**Mini-task:** list the 10 most positive and 10 most negative words; decide which are meaningful (technique words like "chill") vs noise.

### 7.5 Did text help?
**Aim:** don't add complexity without evidence. **Depth:** D4
**Mini-task:** compare CV MAE for numeric-only vs numeric + text. If the gain is smaller than the CV standard deviation, say it didn't help.

**✅ Phase 7 done when:** you have the comparison table and a one-paragraph conclusion.


---

# ⬛ PHASE 8 · EXPLAIN & TUNE

**Phase checkpoint:** a tuned final model, a plain-English SHAP explanation of its top 5 features, and one results table across every model you've built.

### 8.1 Explainability
**Depth:** D3
- [ ] Can read: `feature_importances_` (and know its weaknesses)
- [ ] Can use SHAP: summary/beeswarm plot, interpret direction and size
**How:**
```python
import shap
sv = shap.TreeExplainer(rf)(Xte)
shap.plots.beeswarm(sv)
```
**Mini-task:** write top-5 feature explanations in plain English, compared against your Phase 3 findings.

### 8.2 Hyperparameter tuning
**Aim:** squeeze out performance without cheating. **Depth:** D3
- [ ] Can explain: hyperparameters are settings you choose (depth, trees), parameters are learned
- [ ] Can write: `RandomizedSearchCV`, and an Optuna study
- [ ] Rule: tune using CV on the **training** set only

**How:**
```python
from sklearn.model_selection import RandomizedSearchCV, cross_val_score
params = {"n_estimators": [100, 300, 500], "max_depth": [4, 6, 8, None], "min_samples_leaf": [1, 3, 5, 10]}
s = RandomizedSearchCV(RandomForestRegressor(random_state=42), params, n_iter=15, cv=5,
                       scoring="neg_mean_absolute_error", random_state=42).fit(Xtr, ytr)
s.best_params_, -s.best_score_

import optuna
def objective(trial):
    m = RandomForestRegressor(n_estimators=trial.suggest_int("n", 100, 500),
                              max_depth=trial.suggest_int("d", 3, 12),
                              min_samples_leaf=trial.suggest_int("leaf", 1, 10), random_state=42)
    return -cross_val_score(m, Xtr, ytr, cv=5, scoring="neg_mean_absolute_error").mean()
study = optuna.create_study(direction="minimize"); study.optimize(objective, n_trials=40)
```

### 8.3 Compare & choose
**Aim:** pick a final model rationally. **Depth:** D3
**Mini-task:** one table: model, task, CV score ± std, test score. Choose the simplest model within one std of the best.

### 8.4 Honest final evaluation
**Aim:** a trustworthy number. **Depth:** D4
- [ ] Can explain: the test set is used once, at the end; peeking turns it into a second training set
- [ ] Can explain: why modest R² is expected here (ratings are subjective, recipe text hides technique)
**Mini-task:** report the final test MAE, R², and what that means in rating points.

**✅ Phase 8 done when:** tuned model chosen, test score reported once, SHAP story written.


---

# 🍪 PHASE 9 · PICK & BAKE

**Phase checkpoint:** blind taste-test data logged and a written verdict on whether the model-approved cookie beat the control.

### 9.1 Pick the shortlist
**Aim:** choose the best existing recipe using data. **Depth:** D3
- [ ] Can explain: out-of-fold predictions (every recipe predicted by a model that never saw it)
- [ ] Rule: shortlist = high actual rating AND high predicted rating AND variety (different clusters)

**How:**
```python
from sklearn.model_selection import cross_val_predict
df["pred"] = cross_val_predict(best_model, X, y, cv=5)
short = df[df.rating >= df.rating.quantile(0.95)].sort_values("pred", ascending=False).head(10)
short[["name", "rating", "pred", "cluster", "url"]]
```
**Mini-task:** choose 3 candidates (different clusters) and 1 control (a classic, median-rated recipe).

### 9.2 Sanity-check the winners
**Aim:** parser errors can create fake winners. **Depth:** D3
- [ ] Open each candidate's `url` and compare its real ingredient list with your parsed grams and baker's %
- [ ] Reject any recipe whose numbers don't match, then pick the next one
**Mini-task:** write printable recipe cards (grams) for the 4 recipes into `bake_lab/`.

### 9.3 Experiment design
**Depth:** D4
- [ ] Can explain: control, variable, randomisation, blinding, replication
- [ ] Plan: same flour, same oven, same rack, same tray, same dough size and chill time, same cooling time before tasting
- [ ] Plan: label samples with random codes (A/B/C/D); someone else serves them; randomise order
**How:** `import random; random.shuffle(codes)`

### 9.4 Rubric & logging
**Depth:** D3
- [ ] Score 1-10 for texture, flavour, appearance, overall (and optional comment)
- [ ] Log to `BAKE_TRIAL` and `TASTE_SCORE` in a CSV

### 9.5 Hypothesis testing
**Depth:** D3
- [ ] Can explain: null hypothesis ("no difference"), p-value = how surprising the data would be if there were truly no difference (NOT the probability you're right)
- [ ] Can write: paired comparisons (same tasters rate both): `ttest_rel` or `wilcoxon`
**How:**
```python
from scipy import stats
stats.wilcoxon(candidate_scores, control_scores)    # small samples, same tasters
```

### 9.6 Small-sample honesty
**Depth:** D4
- [ ] Can explain: with 5-10 tasters you can't prove much; report mean difference, spread, and say "suggestive" vs "conclusive" accurately
- [ ] Can explain: effect size matters more than p-value here

### 9.7 Close the loop
**Depth:** D3
- [ ] Add baked recipes + scores as new rows (flagged `source = "own bake"`), retrain, compare predictions vs actual taste scores
- [ ] Write: what the model got right and wrong

**✅ Phase 9 done when:** you can state, with data, which cookie won and how confident you are.


---

# ⭐ STRETCH · DESIGN A NEW RECIPE (optional, after Phase 9)

**Checkpoint:** 3 designed candidates inside safe ranges, each passing a nearest-neighbour check.

### S.1 Optimisation framing
**Depth:** D3
- [ ] Can explain: objective = model's predicted rating; variables = recipe ratios; constraints = allowed ranges
- [ ] Can list your variables (e.g. butter %, sugar %, brown share, egg %, baking soda %, chill, bake temp)

### S.2 Safe ranges & extrapolation
**Depth:** D4
- [ ] Can explain: models are unreliable outside the data they saw
- [ ] Can write: bounds from data percentiles
**How:** `lo, hi = df["butter_pct"].quantile([0.05, 0.95])`
**Mini-task:** table of bounds per variable, plus a note on any variables you fix by hand (e.g. bake temp).

### S.3 Random search
**Depth:** D3
**How:**
```python
import numpy as np
rng = np.random.default_rng(0)
cands = pd.DataFrame({c: rng.uniform(lo[c], hi[c], 5000) for c in vars})
cands["pred"] = model.predict(cands[feature_cols])
cands.nlargest(10, "pred")
```
**Mini-task:** run this first; it's your sanity benchmark for Optuna.

### S.4 Optuna
**Depth:** D3
- [ ] Can write: objective(trial), `suggest_float`, `create_study(direction="maximize")`, `optimize`, `best_params`
**How:**
```python
import optuna
def objective(trial):
    row = {c: trial.suggest_float(c, lo[c], hi[c]) for c in vars}
    return model.predict(pd.DataFrame([row])[feature_cols])[0]
study = optuna.create_study(direction="maximize")
study.optimize(objective, n_trials=300)
study.best_params
```
**Mini-task:** compare Optuna's best with random search's best.

### S.5 Sanity checks
**Depth:** D3
- [ ] Can write: nearest-neighbour distance to real recipes
- [ ] Can apply domain rules (e.g. flour present, leavening within a plausible range, total dough sensible)
**How:**
```python
from sklearn.neighbors import NearestNeighbors
nn = NearestNeighbors(n_neighbors=1).fit(Xtr_scaled)
dist, _ = nn.kneighbors(cand_scaled)     # large distance = unlike anything in the data
```

### S.6 Formula → bakeable recipe
**Depth:** D3
- [ ] Can convert baker's % to grams for a fixed flour weight (e.g. 300 g)
- [ ] Can round to practical amounts (1 g precision)
**How:** `grams = pct / 100 * flour_g`
**Mini-task:** write the 3 candidates + 1 control as printable recipe cards in `bake_lab/`.


---

## 5. Project outcomes

**Skills you'll own (D3+):** pandas cleaning, regex parsing, EDA and visualisation, regression, classification, clustering + PCA, TF-IDF text features, cross-validation, leakage awareness, SHAP, hyperparameter tuning, experiment design, basic hypothesis testing.

**Artifacts you'll have built:**
- Reproducible repo (Git, requirements.txt, tests)
- `data/processed/cookies_clean.csv`: clean, numeric recipe table
- `reports/findings.md` + figures: EDA insights
- Regression, classification and clustering notebooks, with a results table
- Tuned final model + SHAP explanation
- `bake_lab/`: 3 candidates, 1 control, blind-test results
- A written conclusion: did machine learning find a better cookie?

## 6. How to complete it (the routine)

**Per lecture (about one study session):**
1. Read the checklist; tick what you already know. Study only the unticked parts.
2. Do the mini-task in the project; commit.
3. Send Claude: code + output + what confused you. Claude reviews and gives the next step.

**Per phase:** all checklist boxes ticked + checkpoint met + one paragraph in `findings.md` ("what I learned, what broke, what I'd change").

**Working agreement with Claude:**
- Claude explains concepts, reviews your code, hints on bugs, and doesn't write your solutions unless you ask.
- Before any heavy task (long document, research, big files), Claude asks first.
- You can say "just the answer" to skip explanations.

**Next action:** finish Phase 1 (load `items_2.csv`, run the first-look checks), then start Phase 2.