# TrafficCast

TrafficCast is a capstone project on short-term traffic forecasting. It compares seven forecasting methods on 100 traffic sensors in San Diego and evaluates forecasts 15, 30, and 60 minutes ahead.

[Open the live TrafficCast dashboard](https://trafficcast-hari-7dfc98bd.azurewebsites.net/)

## Project overview

The project uses the San Diego subset of [LargeST](https://github.com/liuxu77/LargeST), a large-scale traffic forecasting benchmark. The final experiment selected 100 sensors from 666 training-eligible sensors using random seed `42`.

- **Training:** January 2017 through September 2018
- **Validation:** October through December 2018
- **Held-out test:** January through December 2019
- **Additional evaluation in the capstone report:** Quarterly results through 2021

The pipeline uses chronological splits and excludes rows near split boundaries where forecast targets would cross into another partition. The final all-days test contains 10,184,128 evaluated rows per forecast horizon.

## Results

The table shows RMSE on the **2019 all-days test set**, in vehicles per five-minute interval. Lower values indicate better performance.

| Forecasting method | 15 minutes | 30 minutes | 60 minutes |
| --- | ---: | ---: | ---: |
| Persistence | 38.093 | 47.823 | 68.544 |
| Same time last week | 51.815 | 51.839 | 51.889 |
| Simple exponential smoothing (SES) | 36.466 | 46.972 | 68.370 |
| LightGBM A | 30.229 | 34.401 | 41.211 |
| LightGBM B | 28.644 | 31.219 | 34.108 |
| XGBoost A | 30.099 | 34.273 | 41.042 |
| **XGBoost B** | **28.523** | **31.096** | **33.916** |

XGBoost B achieved the lowest RMSE at all three horizons. At 60 minutes, it reduced RMSE by **50.5%** relative to persistence. LightGBM B reduced it by **50.2%** and is the model used in the dashboard replay.

The full [comparison CSV](results/comparison.csv) contains 42 rows covering seven methods, three forecast horizons, and two evaluation subsets. It includes RMSE, MAE, median normalized RMSE, and row counts.

## Verify the published results

From the repository folder, run these commands in PowerShell with Python 3.12 installed:

```powershell
py -3.12 -m venv .venv
& .\.venv\Scripts\python.exe -m pip install -r requirements.txt
& .\.venv\Scripts\python.exe .\run.py verify --results .\results\comparison.csv
```

Expected output:

```text
[PASS] 42 result rows; 7 methods; complete keys and matching counts
```

This command validates the saved results table, including the expected combinations and matching row counts. Recomputing the metrics requires the original input caches and, for replay commands, the corresponding saved run artifacts.

## Dashboard

The dashboard replays historical LightGBM B forecasts for the 100 selected sensors. It shows observed traffic, predicted traffic, and signed forecast errors on a hexagon map. Red indicates that the prediction exceeded the observation, blue indicates that it fell below the observation, and grey marks hexagons without an available observation.

The error map uses a fixed symmetric colour scale of approximately ±103.1 vehicles per five-minute interval. Colours saturate at the display limits. The map is a historical replay, and the selected date and time refer to the original observations.

### Run locally

Local startup requires the prepared `dashboard_data` export. The export is stored separately from this repository. If you have it, place the folder next to `run.py`, then run:

```powershell
& .\.venv\Scripts\python.exe .\run.py dashboard --dashboard-data .\dashboard_data
```

Open [http://127.0.0.1:8050](http://127.0.0.1:8050). Press `Ctrl+C` in PowerShell to stop the server. Reviewers without the export can use the live dashboard link above.

## Repository contents

| Path | Purpose |
| --- | --- |
| `run.py` | Command-line entry point for verification, training, replay, exports, and the dashboard |
| `data.py` | Input checks and chronological data splits |
| `features.py` | Feature and forecast target construction |
| `models.py` | Forecasting model definitions |
| `evaluate.py` | Evaluation metrics, results verification, and replay support |
| `dashboard.py` | Interactive Dash and Plotly application |
| `requirements.txt` | Dependencies for results verification and dashboard startup |
| `results/comparison.csv` | Verified 2019 comparison results |

Run `python run.py --help` to see all available commands. Training and model replay have additional dependencies and require the original project inputs.

## Data source and author

**Data source:** [LargeST — A Benchmark Dataset for Large-Scale Traffic Forecasting](https://github.com/liuxu77/LargeST), NeurIPS 2023 Datasets and Benchmarks Track.

**Author:** Hari Babu Mallekedi, M.S. Data Science and Analytics, SUNY Polytechnic Institute.
