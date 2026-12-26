# Football Match Outcome Prediction Based on Match Statistics v2

Predicting home win, draw or away win **before kickoff**, and testing whether expected goals (xG) improves the prediction.

> **Status:** in progress. There are no results yet.

## What changed from v1

This is a follow-up to my [undergraduate thesis](https://github.com/AlbarR19/bachelor-thesis). The thesis used statistics from the match being predicted, such as the half-time score and shots, so it classified finished matches. In v2, every feature comes only from earlier matches.

| | v1 (thesis) | v2 |
|---|---|---|
| Features | Stats from the match itself | Earlier matches only |
| Leagues | Premier League | Premier League, La Liga, Serie A |
| Seasons | 2017/18 to 2023/24 | 2017/18 to 2025/26 |
| xG source | Opta, via FBref | Understat |

## Approach

Features:

- **Elo ratings**, from match results
- **Dixon-Coles attack and defence strengths**, from goals
- **Rolling form**, from xG, shots, shots on target and corners

Random Forest, XGBoost and logistic regression models are trained with and without the xG features, then compared.

| Seasons | Use |
|---|---|
| 2017/18 | Warm-up, so ratings can settle |
| 2018/19 to 2023/24 | Training |
| 2024/25 | Validation |
| 2025/26 | Test |

## Data

About 10,260 matches. xG comes from [Understat](https://understat.com) and match statistics from [football-data.co.uk](https://www.football-data.co.uk). The dataset is not included in this repository.

## Setup

Developed with Python 3.12.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

On macOS, XGBoost also needs OpenMP: `brew install libomp`.

## License

[MIT](LICENSE)
