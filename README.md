# Football Match Outcome Prediction Based on Match Statistics v2

Predicting home win, draw or away win **before kickoff**, and testing whether expected goals (xG) improves the prediction.

**Main finding:** on the unseen 2025/26 season, adding xG made no measurable difference. The models predicted about 52% of results correctly, compared with 44% for always picking the home team.

## Results

Final test on 2025/26: 1,752 matches from five leagues, run once with settings locked beforehand. For log loss and Brier score, lower is better.

| Model | Accuracy without xG | Accuracy with xG | Log loss without xG | Log loss with xG | Brier without xG | Brier with xG |
|---|---|---|---|---|---|---|
| Random Forest | 52.0% | 51.9% | 0.9889 | 0.9891 | 0.5893 | 0.5894 |
| Logistic regression | 51.5% | 51.8% | 0.9887 | 0.9892 | 0.5896 | 0.5899 |
| Ordered logit | 51.3% | 51.9% | 0.9901 | 0.9900 | 0.5906 | 0.5904 |
| CatBoost | 51.7% | 52.0% | 0.9900 | 0.9903 | 0.5900 | 0.5903 |
| XGBoost | 51.7% | 51.9% | 0.9910 | 0.9910 | 0.5904 | 0.5904 |
| *Dixon-Coles alone* | 52.2% | – | 0.9961 | – | 0.5942 | – |
| *Elo only* | 50.8% | – | 1.0014 | – | 0.5982 | – |
| *Always home* | 44.0% | – | 1.0720 | – | 0.6484 | – |

![Log loss of each model and baseline on 2025/26](results/figures/models_vs_baselines.png)

### Does xG help?

![Change in log loss when xG is added, for each model and season](results/figures/xg_effect.png)

- **Not measurably.** Averaged over the five models, adding xG changed log loss by +0.0002 on the test season, with a 95% interval of −0.0013 to +0.0018. This average was chosen as the main result before the test was run.
- **An early gain did not last.** On the 2024/25 validation season, all five models were slightly better with xG (−0.0012 on average), but that was already within noise.
- **What this does not show:** that xG is useless. Here it is added on top of Elo, Dixon-Coles, shots, shots on target and corners, which probably carry much of the same information.

### Results per league

These are the same 2025/26 predictions, split by league. Each score is the average of the five models. This split was added after the final test, so it describes the result and is not a separate test.

| League | Matches | Accuracy, always home | Accuracy without xG | Accuracy with xG | Log loss without xG | Log loss with xG | Change in log loss with xG (95% interval) |
|---|---|---|---|---|---|---|---|
| Premier League | 380 | 42.6% | 47.7% | 48.6% | 1.0282 | 1.0280 | −0.0002 (−0.0039 to +0.0037) |
| La Liga | 380 | 48.9% | 52.1% | 52.3% | 0.9759 | 0.9760 | +0.0001 (−0.0030 to +0.0032) |
| Serie A | 380 | 38.9% | 52.0% | 52.4% | 0.9908 | 0.9923 | +0.0015 (−0.0015 to +0.0047) |
| Bundesliga | 306 | 43.8% | 54.6% | 54.3% | 0.9668 | 0.9659 | −0.0009 (−0.0051 to +0.0033) |
| Ligue 1 | 306 | 46.1% | 52.6% | 52.7% | 0.9806 | 0.9810 | +0.0004 (−0.0033 to +0.0042) |

![Change in log loss when xG is added, for each league and season](results/figures/xg_effect_per_league.png)

- **No league had a clear xG gain in both seasons.** The largest gain was in the Premier League in 2024/25 (−0.0038), where the interval only just excluded zero. With ten league and season combinations, one such result can happen by chance. In 2025/26 the Premier League change was only −0.0002.
- **The Premier League was the hardest to predict in 2025/26.** It had the lowest accuracy and the highest log loss. The Bundesliga had the best scores, but in 2024/25 it had the worst, so one season does not show which league is easier.
- **The models beat always picking the home team in every league.** The accuracy gain was smallest in La Liga, where home teams won 49% of matches.

### Other findings

- **The combined features help.** Every model had a better log loss than Elo or Dixon-Coles alone. In accuracy, Dixon-Coles alone was level with the best models.
- **Simple models kept up.** Logistic regression did about as well as Random Forest, XGBoost and CatBoost.
- **Draws are still unsolved.** About a quarter of matches end in a draw, but no model picked more than about 1% of them correctly. A draw is rarely the most likely single result, so the predicted probabilities are more useful than the picks.

## What changed from v1

This is a follow-up to my [undergraduate thesis](https://github.com/AlbarR19/bachelor-thesis). The thesis used statistics from the match being predicted, such as the half-time score and shots, so it classified finished matches. In v2, every feature comes only from earlier matches.

That makes v2 a harder task, so its accuracy should not be compared directly with the thesis (up to 66.5%).

| | v1 (thesis) | v2 |
|---|---|---|
| Features | Stats from the match itself | Earlier matches only |
| Leagues | Premier League | Premier League, La Liga, Serie A, Bundesliga, Ligue 1 |
| Seasons | 2017/18 to 2023/24 | 2017/18 to 2025/26 |
| xG source | Opta, via FBref | Understat |

## Approach

Features, all calculated separately for each league from earlier matches only:

- **Elo ratings**, from match results
- **Dixon-Coles attack and defence strengths**, from goals, plus the model's own win, draw and loss probabilities. It is refitted every week, and recent matches count more.
- **Rolling form**, from xG, shots, shots on target and corners over each team's last 5 or 10 matches

Promoted teams start at the average level of the teams that were relegated.

Models, each trained with and without the xG features:

- **Tree-based:** Random Forest, XGBoost and CatBoost
- **Linear:** logistic regression as a baseline, and ordered logit, which treats a draw as the middle result

Dixon-Coles is also used on its own as a benchmark. It only uses goals, so it has no xG version.

| Seasons | Use |
|---|---|
| 2017/18 | Warm-up, so ratings can settle |
| 2018/19 to 2023/24 | Training and tuning |
| 2024/25 | Validation |
| 2025/26 | Final test, used once |

To keep the comparison fair, every model got the same number of tuning tries with and without xG. Each try was trained on past seasons and scored on the next one. Before the final test, the models were retrained on 2018/19 to 2024/25. Scores for the tree-based models are averages over 10 random seeds.

Automated tests check for leakage. They scramble every statistic from a given date onward. They then check that no feature up to and including that date changes.

## Limitations

- xG comes from Understat's model. Another provider's xG, such as Opta's, could give a different answer.
- The test covers one season. An effect smaller than about 0.002 in log loss would be hard to detect.
- The models do not know about injuries, line-ups, transfers, rest days or bookmaker odds.

## Data

16,111 matches. xG comes from [Understat](https://understat.com), through the archive at [xgtables.io](https://www.xgtables.io/understat-data/), and match statistics from [football-data.co.uk](https://www.football-data.co.uk). The dataset is not included in this repository.

One match, Union Berlin against Bochum in December 2024, was later awarded 0-2 by a sports court. The 1-1 score from the pitch is used here.

## Setup

Developed with Python 3.12.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

On macOS, XGBoost also needs OpenMP: `brew install libomp`.

## Run

The tests work without the dataset. Tests that need it are skipped.

```bash
python -m pytest
```

To rerun everything, put your own data in `data/merged/all_matches.csv`, one row per match, with these columns: `Date`, `league`, `season` (starting year), `HomeTeam`, `AwayTeam`, `FTHG`, `FTAG`, `FTR`, `HxG`, `AxG`, `xg_unreliable`, `HS`, `AS`, `HST`, `AST`, `HC`, `AC`.

```bash
python -m src.build_dataset   # build the pre-match features
python -m src.train           # tune and train every model
python -m src.evaluate        # score them on 2024/25
python -m src.per_league      # split the saved predictions by league
python -m src.plots           # draw the charts
```

`src/final_test.py` ran the final test. It refuses to run again while `results/test_metrics.csv` exists.

## License

[MIT](LICENSE)
