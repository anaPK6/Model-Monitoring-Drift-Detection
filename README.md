# Model Monitoring & Drift Detection

Simulates real-world data drift scenarios and measures their impact on ML model performance using multiple statistical drift detection techniques.

## Architecture

```
Reference Data (Training Distribution)
        │
        ├──► Train Reference Model (RandomForest)
        │
        ├──► Simulate Drift Scenarios
        │       ├── No Drift (control)
        │       ├── Gradual Drift (slow mean shift)
        │       ├── Sudden Drift (abrupt change)
        │       ├── Covariate Drift (variance increase)
        │       └── Seasonal Drift (periodic oscillation)
        │
        ├──► Statistical Drift Detection
        │       ├── KS Test
        │       ├── PSI (Population Stability Index)
        │       ├── Jensen-Shannon Divergence
        │       └── Wasserstein Distance
        │
        └──► Performance Impact Analysis
                └── Accuracy/F1 drop correlation with drift severity
```

## Drift Detection Methods

| Method         | Type           | Best For                            |
|----------------|----------------|-------------------------------------|
| KS Test        | Hypothesis test| General distributional changes       |
| PSI            | Binned metric  | Production scoring model monitoring  |
| JS Divergence  | Information    | Symmetric distribution comparison    |
| Wasserstein    | Distance       | Capturing magnitude of shift         |
| Page-Hinkley   | Sequential     | Streaming/real-time change detection |

## Setup

```bash
pip install -r requirements.txt
```

## Project Structure

```
├── src/
│   ├── data_simulator.py    # 5 drift scenario generators
│   ├── drift_detector.py    # 5 statistical detection methods
│   └── monitor.py           # End-to-end monitoring pipeline
├── notebook.ipynb           # Full demo with visualizations
├── requirements.txt
└── README.md
```
