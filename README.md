# CS 7830 Final Project: Goal and Pass Prediction from StatsBomb Open Data
Darpan Chapagain, Anish Sherchan, Siddhartha Shrestha, Fall 2026

The report is `paper/goal-pass-predictor-report.pdf`.

The notebooks are in `notebooks/` and share the code in `src/`. Run all cells in each notebook, in this order. Each one saves files that the later ones read.

1. `01_clean_shots.ipynb`: cleans the shots
2. `02_clean_passes.ipynb`: cleans the passes (matches with 360 data only)
3. `04_goal_features.ipynb`: the 42 shot features
4. `05_goal_baselines.ipynb`: floor, logistic regression from scratch, XGBoost
5. `06_pass_model.ipynb`: pass model
6. `07_danger_model.ipynb`: danger model
7. `09_team_cards.ipynb`: team cards
8. `10_tactics.ipynb`: risk map, team styles, influential players
9. `03_eda.ipynb`: EDA (needs the outputs of 02, 04 and 10)
10. `11_player_tables.ipynb`: player tables for Deep Sets
11. `12_neural_models.ipynb`: MLP and Deep Sets
12. `13_results.ipynb`: Table II, bootstrap intervals, ablations, SHAP

`00_check.ipynb` is a quick check that the data loads. There is no notebook 08.

The notebooks download the StatsBomb open data with statsbombpy the first time they run and save it in `data/raw`, so the data is not stored here. The first download takes a while. After that, every notebook reads the saved copy. Results and figures go to `outputs/`.

No errors on our machines. We developed using these package versions (also in `requirements.txt`):

* Python 3.12.10 (Anish used 3.12.6, Siddhartha 3.13.18)
* numpy 2.5.4, pandas 3.1.1, scikit-learn 1.9.1, xgboost 3.4.1, torch 2.15.0 (CPU build)
* also statsbombpy, matplotlib, shap and pyarrow
