# Fairness in Machine Learning: Medical Insurance Costs

Assignment 2 for the course **Ethics of Data Science** ("Debates on Ethics of Data Science") at the Universitat Politecnica de Catalunya (UPC), Barcelona.

Authors: Tommaso Bergonzoni, Berfin Korkmaz

## Overview

The project studies group fairness in a classifier that predicts individual medical costs, using **sex** as the sensitive attribute.

The motivation comes from insurance pricing. Charging men and women different premiums based on average cost differences has been ruled discriminatory, for example by the Test-Achats ruling of the Court of Justice of the European Union (C-236/09, 2011) and under the US Affordable Care Act. Even when sex is excluded from a model, indirect discrimination can still occur through correlated (proxy) variables. The notebook measures how large the disparity between groups is and how different mitigation strategies affect both fairness and predictive performance.

## Dataset

[Medical Cost Personal Dataset](https://raw.githubusercontent.com/stedy/Machine-Learning-with-R-datasets/master/insurance.csv) (1338 rows, no missing values). It is downloaded directly from GitHub when the notebook runs, so no local data file is needed.

| Feature    | Type        | Description                          |
|------------|-------------|--------------------------------------|
| `age`      | numerical   | Age of the beneficiary               |
| `sex`      | categorical | `female` / `male` (sensitive attribute) |
| `bmi`      | numerical   | Body mass index                      |
| `children` | numerical   | Number of dependents                 |
| `smoker`   | categorical | `yes` / `no`                         |
| `region`   | categorical | US region of residence               |
| `charges`  | numerical   | Individual medical costs (target)    |

The original target `charges` is continuous. Since the fairness framework seen in the course is designed for classification, it is binned into five classes:

| Class         | Samples |
|---------------|---------|
| 0-5000        | 359     |
| 5000-10000    | 353     |
| 10000-20000   | 353     |
| 20000-40000   | 194     |
| >40000        | 79      |

## Method

- **Fairness definitions**: Demographic Parity and Equalized Odds, as introduced in the course. In practice the evaluation reports the Demographic Parity Ratio (DPR) and the per-group differences in accuracy, balanced accuracy, macro recall and selection rate, all computed with `fairlearn.metrics.MetricFrame`. A DPR below 0.80 is used as the usual indicator of disparate impact.
- **Split**: 70/30 train/test split, stratified on the target, `random_state=42`.
- **Classifier**: multinomial (softmax) logistic regression in a scikit-learn `Pipeline`, with `StandardScaler` on numerical features and `OneHotEncoder` on categorical ones.

Five models are compared:

1. **Baseline**: all features, including `sex`.
2. **Sensitive feature removed**: `sex` dropped ("fairness through unawareness").
3. **Proxy feature removed**: `sex` and `smoker` dropped. `smoker` is selected by looking at the correlation of every encoded feature with `sex`.
4. **Proxy features removed**: `sex`, `smoker` and `bmi` dropped.
5. **Correlation Remover**: pre-processing with `fairlearn.preprocessing.CorrelationRemover`, which projects out the linear correlation between the features and the sensitive attribute. It was preferred to the prototype-based representation learning seen in class because that method targets binary classification, while this task has five classes.

## Results

| Model                          | Balanced accuracy | Demographic Parity Ratio | Accuracy difference (max-min) |
|--------------------------------|-------------------|--------------------------|-------------------------------|
| Baseline                       | 0.801             | 0.703                    | 0.064                         |
| Sensitive feature removed      | 0.793             | **0.909**                | **0.009**                     |
| Proxy removed (`smoker`)       | 0.503             | 0.901                    | 0.052                         |
| Proxies removed (`smoker`, `bmi`) | 0.472          | 0.880                    | 0.027                         |
| Correlation Remover            | 0.472             | 0.880                    | 0.027                         |

Main findings:

- The **baseline** is accurate (80.1% balanced accuracy) but unfair: the DPR of 0.70 is below the 0.80 threshold, with selection rates of 30.1% for women and 21.2% for men, and accuracy is 6.4 points higher for men.
- **Removing `sex`** is the best trade-off in this setting. DPR rises to 0.91, the accuracy gap between groups almost disappears (0.9 points), and balanced accuracy drops by less than one point.
- **Removing proxies** keeps the fairness metrics high but makes the model much less useful (balanced accuracy around 47-50%, against a 20% random baseline for five classes), because `smoker` and `bmi` are the strongest predictors of medical costs.
- The **Correlation Remover** gives the same numbers as model 4 (see the note below), so in this run it does not improve on simple feature removal.

The notebook also contains a bar chart comparing balanced accuracy and DPR across all five strategies.

### Notes and limitations

- In the Correlation Remover cell the preprocessor reuses `numerical_cols` and `categorical_cols` from model 4, where `sex`, `smoker` and `bmi` had already been excluded. As a consequence no `sex` column reaches `CorrelationRemover` (`sensitive_feature_ids` is empty), and the model is effectively identical to model 4, which explains the identical results. Rebuilding the column lists with all features before this step would give a proper evaluation of the method.
- The text under model 2 mentions a DPR of 0.865, while the printed output (and the table above) is 0.909.
- Only one sensitive attribute and one train/test split are evaluated, so the numbers carry some variance.

## Running the notebook

The notebook (`Fairness_in_Machine_Learning.ipynb`) was developed and run on **Google Colab**.

1. Open [Google Colab](https://colab.research.google.com/) and upload the notebook (File > Upload notebook), or open it from Google Drive / GitHub.
2. Runtime type: **Python 3**, hardware accelerator **CPU** (the default). No GPU or TPU is needed: the dataset is small and the models are logistic regressions, so the whole notebook runs in a few seconds.
3. An internet connection is required, since the dataset is fetched from GitHub.
4. Run all cells (Runtime > Run all). The first cell installs `fairlearn` with `!pip install fairlearn`; every other library is preinstalled on Colab.

The outputs saved in the notebook were produced with Python 3.12, scikit-learn 1.6.1, fairlearn 0.13.0, pandas 2.2.2 and numpy 2.0.2.

**Compatibility note**: the models use `LogisticRegression(multi_class='multinomial', ...)`. The `multi_class` argument was deprecated in scikit-learn 1.5 and removed in 1.7. If the Colab runtime ships scikit-learn 1.7 or later, either remove that argument (multinomial is already the default) or pin the version:

```bash
pip install "scikit-learn<1.7" fairlearn
```

### Running locally

The notebook can also be run in a local Jupyter environment:

```bash
pip install "scikit-learn<1.7" fairlearn pandas numpy matplotlib seaborn jupyter
```

```bash
jupyter notebook Fairness_in_Machine_Learning.ipynb
```

The `display(...)` call in the final cell is available automatically inside Jupyter and Colab.

## References

- Court of Justice of the European Union (2011). *Test-Achats ruling (C-236/09)*.
- U.S. Department of Health & Human Services (2012). *The Affordable Care Act and Women*.
- European Commission (2012). *EU rules on gender-neutral pricing in insurance*.
- [Fairlearn documentation](https://fairlearn.org/)
