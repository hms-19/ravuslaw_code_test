# FX Price Prediction — Coding Test

A minimal FX time-series project that cleans data, engineers features, trains an
XGBoost classifier, and serves predictions via FastAPI.

## Requirements

- Python 3.11+
- Dependencies listed in `requirements.txt`

## Setup

On macOS, XGBoost may require OpenMP. Install it with Homebrew if `pip install` or
`import xgboost` fails with a missing `libomp` error:

```bash
brew install libomp
```

Then create the virtual environment and install dependencies:

```bash
python3 -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Project Structure

```text
project/
├── data/
│   └── dirty_fx_data.csv
├── src/
│   ├── data_cleaning.py
│   ├── feature_engineering.py
│   ├── train.py
│   └── predict.py
├── app.py
├── model.pkl
├── requirements.txt
└── README.md
```

## Usage

### 1. Build features

```bash
python src/feature_engineering.py
```

Runs data cleaning and feature engineering, then writes `data/processed_fx_data.csv`.

### 2. Train model

```bash
python src/train.py
```

Trains an XGBClassifier on an 80/20 chronological split and saves
`model.pkl` at the project root. Metrics are printed to the console.

### 3. Run API

```bash
uvicorn app:app --reload
```

Endpoints:

- `GET /` — health check
- `POST /predict` — predict next price direction

Example request:

```bash
curl -X POST http://127.0.0.1:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"close": 1.10, "volume": 500, "sma20": 1.099, "rsi": 55.0}'
```

Example response:

```json
{"prediction": 1, "probability": 0.62}
```

## Data Leakage Prevention

- Features use only past data (`rolling()`, `shift(1)`, `diff()` on current/past rows).
- Train/test split is chronological with no shuffling.
- The target column uses the next close as a label only and is excluded from features.

## Model

- **Algorithm:** XGBClassifier (100 estimators)
- **Features:** Close, Volume, SMA20, RSI
- **Target:** 1 if next close > current close, else 0


## Explaination
- I used an AI agent to assist with coding, but the project structure and core logic were entirely designed by me and understand the code.
- When data cleaning, I forward-fill missing values and cap outliers instead of removing them. Removing them can disrupt the time-series structure, so capping is a better approach for training time-series data.
- During feature engineering, I calculated the 20-period SMA and 14-period RSI using a rolling method that only uses past data, which helps avoid data leakage. While calculating the target, I removed the last row because it contains NaN values.
- For the classification model, I first chose Random Forest, which worked well as a baseline model. However, when I tested it, the accuracy was not as expected, so I switched to XGBoost, which improved the results significantly. I compared three classification models, and XGBoost performed best for time-series data and worked well even with a smaller dataset for testing.
- The current model accuracy is around 43%, mainly due to the limited number of features and the small dataset. I believe the performance can be improved by adding more features, such as EMA, MACD, Momentum, and other technical indicators in a real-world project. For now, I trained the model primarily for the coding test and made an effort to improve its accuracy. 



Thanks for your review 