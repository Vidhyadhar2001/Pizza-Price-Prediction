# Pizza Price Prediction using Machine Learning and EvalML AutoML

A regression project that predicts pizza prices from product attributes such as company, diameter, toppings, variant, size, extra sauce, and extra cheese.

The project compares traditional machine-learning models with an automated machine-learning workflow using **EvalML**.

## Project workflow

1. Load the pizza dataset.
2. Inspect and clean the data.
3. Explore the features using visualizations.
4. Convert the price and diameter columns into numeric values.
5. Apply One-Hot Encoding to categorical features.
6. Split the data into training and testing sets.
7. Train and evaluate:
   - XGBoost Regressor, with hyperparameter tuning using `GridSearchCV`.
   - Support Vector Regressor (SVR).
8. Use EvalML AutoML to search and rank regression pipelines.
9. Evaluate the selected pipeline and generate predictions.
10. Save the trained pipeline.

## Repository structure

```text
Pizza-Price-Prediction/
├── data/
│   └── README.md
├── notebooks/
│   └── Pizza_Price_Prediction.ipynb
├── models/
│   └── README.md
├── results/
│   └── README.md
├── README.md
├── requirements.txt
├── .gitignore
└── LICENSE (optional; add a license only after choosing one)
```

## Dataset

The notebook expects a CSV file named `pizza_v2.csv`.

Place it here:

```text
data/pizza_v2.csv
```

The dataset is not included in this repository. Add it only if its source license/terms allow redistribution. See [`data/README.md`](data/README.md) for details.

The notebook originally read the CSV from a Google Drive path. The GitHub-ready copy has been adjusted to read from the repository's `data/` directory.

## Requirements

- Python 3.10 or 3.11 is a sensible starting point for creating a reproducible environment, but EvalML dependency compatibility can vary by release.
- Packages are listed in [`requirements.txt`](requirements.txt).
- The original notebook was run in Google Colab and includes EvalML compatibility workarounds. A clean local environment may require adjustments if package versions differ.

### Run locally

1. Clone this repository:

   ```bash
   git clone https://github.com/YOUR-USERNAME/Pizza-Price-Prediction.git
   cd Pizza-Price-Prediction
   ```

2. Create and activate a virtual environment:

   **Windows**
   ```bash
   python -m venv .venv
   .venv\Scripts\activate
   ```

   **macOS/Linux**
   ```bash
   python -m venv .venv
   source .venv/bin/activate
   ```

3. Install dependencies:

   ```bash
   python -m pip install --upgrade pip
   pip install -r requirements.txt
   ```

4. Put `pizza_v2.csv` inside the `data/` directory.

5. Start Jupyter:

   ```bash
   jupyter notebook
   ```

6. Open `notebooks/Pizza_Price_Prediction.ipynb` and run the cells from top to bottom.

### Run in Google Colab

Upload/open the notebook in Colab and make the dataset available at the path expected by the notebook. If using the repository layout, upload `pizza_v2.csv` and adjust the CSV path to the location where it is stored in Colab.

## Models and evaluation

The notebook experiments with XGBoost, SVR, and EvalML-generated pipelines.

### Results recorded in the uploaded notebook

| Experiment | Recorded metric | Value |
|---|---:|---:|
| XGBoost (manual model) | MAE | 6,661.87939 |
| XGBoost (manual model) | RMSE | 13,249.83008 |
| XGBoost (manual model) | R² as printed in notebook | 0.88017 |
| SVR | MAE | 28,589.41216 |
| SVR | RMSE | 39,201.71636 |
| SVR | R² as printed in notebook | -50,320,695.04556 |
| EvalML first AutoML search, best CV mean R² | R² | 0.869343 |
| EvalML first AutoML pipeline, held-out test score | R² | 0.968591 |
| EvalML second search configured with objective `R2`, held-out test score | R² | -0.578634 |

**Important evaluation note:** the notebook calculates the manual XGBoost and SVR R² scores as `r2_score(predictions, y_test)`. The conventional and correct argument order is `r2_score(y_test, predictions)`. Therefore, the manually printed R² values above should not be treated as validated scores until recalculated. MAE and RMSE calls use the expected true-values/predictions order.

The second EvalML search's test score is negative in the saved notebook output; it should not be presented as a successful result. Use the results from the exact run you reproduce, and document any changes to the data split or package versions.

## Model artifact

The notebook saves the selected EvalML pipeline as `model.pkl`. Model files are intentionally not committed by default because they can be large and may be environment/version dependent. If you choose to publish a model, include its training details, package versions, and a note explaining how to load it.

## Reproducibility and limitations

- The notebook's train/test split does not set `random_state`, so results can vary between runs.
- The dataset is described in the notebook as incomplete and may have limited features.
- EvalML installation and compatibility can depend on Python and dependency versions. The notebook contains compatibility patches used in its original Colab run; do not assume those patches are needed or suitable in every environment.
- Do not commit private credentials, personal files, temporary files, or datasets you are not permitted to redistribute.

## Future improvements

- Set a fixed `random_state` for reproducible train/test splits.
- Correct and recalculate R² using `r2_score(y_test, predictions)`.
- Compare models using the same split and consistent evaluation metrics.
- Add a separate prediction script or web interface if deployment is planned.
- Record the exact Python and library versions from the environment used for the final run.

## Author

Add your name, GitHub profile, and project contact details here if you want them displayed publicly.

## License

No license is included by default. Add a license only after deciding how you want others to use, modify, and distribute your code. Dataset licensing is separate from code licensing.
