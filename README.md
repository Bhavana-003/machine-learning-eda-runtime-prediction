# Machine Learning-Based EDA Runtime Prediction

Predicts Yosys synthesis runtime from design metrics and measurements collected during a quick elaboration step.

## Dataset

- 250 measured synthesis runs
- 64 design modules
- 6 open-source projects: `picorv32`, `serv`, `sha256`, `verilog-axi`, `verilog-ethernet`, and `zipcpu`
- 4 synthesis flows
- Measurements collected with Yosys 0.33 on a single CPU core

The included `eda_runs.csv` contains measured data, not synthetic data.

## Models and evaluation

The training script compares Linear Regression and Random Forest Regression using 5-fold GroupKFold cross-validation, keeping each design module grouped in one fold.

Results from the included dataset and current training run:

| Model | MAE (s) | RMSE (s) | R² | Median percentage error |
|---|---:|---:|---:|---:|
| Linear Regression | 2.435 | 8.994 | -0.711 | 42.19% |
| Random Forest | 1.101 | 3.285 | 0.772 | 24.19% |

Results can vary if the dataset or library versions change. The dataset is relatively small, measurements come from one machine, and there is one run per case. Modules from the same project may occur in both training and test folds.

## Run the machine-learning training (Windows / macOS / Linux)

Python 3.9 or newer is recommended. From this project directory:

```bash
python -m venv .venv
```

Activate the environment on Windows PowerShell:

```powershell
.venv\Scripts\Activate.ps1
```

On macOS/Linux:

```bash
source .venv/bin/activate
```

Install dependencies and run:

```bash
python -m pip install -r requirements.txt
python train.py
```

The script reads the included `eda_runs.csv` and generates model files (`linear_regression.joblib`, `random_forest.joblib`), an updated `metrics.csv`, and `predictions.png`.

## Re-collect measurements

`collect.py` is optional; it is not needed to train using the included CSV. To collect new measurements, install Yosys, clone the listed Verilog design repositories into a `designs/` directory, then run `python collect.py`. The collector uses `os.wait4`, so it is intended for Unix-like environments (such as Linux or WSL), not native Windows PowerShell.

## Technologies

Python, Pandas, NumPy, Scikit-learn, Matplotlib, Joblib, Yosys, Verilog.
