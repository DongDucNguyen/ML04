# Decision Trees, Random Forest and Gradient Boosting — Dry Bean dataset

| File | Content |
|---|---|
| `Problem1_Decision_Trees.ipynb` | Problem 1: own ID3 implementation (NumPy), its verification, scikit-learn unconstrained / pre-pruned / cost-complexity-pruned trees, a variance experiment, interpretation and the final test evaluation. |
| `Problem2_Ensembles.ipynb` | Problem 2: bagging vs. random forest with valid-only OOB evaluation (tree count, feature-subset size, seeds), XGBoost (learning rate, depth, early stopping), MDI vs. permutation importance, a fair comparison of the four model families and the final test evaluation. |
| `common.py` | Shared data download, duplicate removal, the fixed stratified 60/20/20 partition, metrics and bootstrap helpers. Both notebooks use it. |
| `data/` | `drybean.zip` (downloaded from UCI automatically) and `splits.csv` (the partition of every row). |
| `results/` | Frozen choices: `p1_selected_tree.json` (written by Problem 1, read by Problem 2) and `final_model.json`. |

## Reproduce

```bash
pip install -r requirements.txt
jupyter nbconvert --to notebook --execute --inplace Problem1_Decision_Trees.ipynb   # ~2 min
jupyter nbconvert --to notebook --execute --inplace Problem2_Ensembles.ipynb        # ~10-15 min
```

Run Problem 1 first. It creates `data/splits.csv` and `results/p1_selected_tree.json`; Problem 2 checks the partition against `splits.csv` and reuses the selected tree. All randomness is seeded: `SPLIT_SEED = 42` for the partition and `SEED = 0` for the models (plus explicit seed loops where seeds are studied).

## Our code vs. library code
* **Ours, marked `[OWN]`:** `QuantileDiscretizer`, `entropy`, `information_gain` and `ID3Classifier` (Problem 1); the valid-only OOB evaluation with an independent out-of-bag count, tree strength/agreement, grouped permutation importance and the vectorized bootstrap (Problem 2); everything in `common.py`.
* **Library, marked `[LIBRARY]`:** scikit-learn `DecisionTreeClassifier`, `BaggingClassifier`, `RandomForestClassifier`, `permutation_importance`; `xgboost.XGBClassifier`.
