
# Collaborative Air Quality Prediction — SMA & GNN

![Java](https://img.shields.io/badge/Java-17-orange)
![Python](https://img.shields.io/badge/Python-3.11%2B-blue)
![JADE](https://img.shields.io/badge/JADE-4.6.0-green)
![PyTorch](https://img.shields.io/badge/PyTorch-GNN-red)
![Tests](https://img.shields.io/badge/Tests-31%20passed-green)
![Status](https://img.shields.io/badge/Status-Functional-green)

## Overview

A collaborative air quality prediction system combining
Multi-Agent Systems (MAS) and Graph Neural Networks (GNN).

Air quality monitoring stations are represented by autonomous
JADE agents that exchange environmental measurements using
FIPA-ACL messages.

A Graph Neural Network uses the spatial relationships between
stations to predict PM2.5 concentrations one hour ahead.

The integrated system supports configurations of 3 and 12
stations, historical data replay, REST-based inference and
live visualization through a Streamlit dashboard.

## Academic Context

- Master's degree: Big Data, Artificial Intelligence and Advanced Applications
- Module: Multi-Agent Systems
- Academic year: 2026–2027
- Group: 6

## Team Members

| Member | Responsibility |
|---|---|
| Ali Nouar | Multi-Agent Systems, JADE and system integration |
| Souhail El Bettachi | Data preprocessing and graph construction |
| Youssef Benayed | GNN development, evaluation and REST API |
| Mohamed Bakkouri | Dashboard and data visualization |

## Objectives

- Process real-world air quality and meteorological data.
- Model monitoring stations as autonomous agents.
- Implement collaborative communication using FIPA-ACL.
- Represent spatial relationships as a graph.
- Predict PM2.5 concentrations one hour ahead.
- Compare individual and collaborative prediction models.
- Visualize historical observations and live simulation results.

## System Architecture

```mermaid
flowchart TD
    A[Beijing Air Quality Dataset] --> B[Data Preprocessing]
    B --> C[Spatial Graph Construction]
    B --> D[ReplayClock Agent]
    D --> E[Station Agents]
    E <-->|FIPA-ACL| F[Neighbor Station Agents]
    E --> G[Coordinator Agent]
    F --> G
    G --> H[Prediction Agent]
    H <-->|HTTP JSON| I[FastAPI]
    C --> J[GNN Model]
    I <--> J
    H --> K[DashboardExporter]
    K --> L[Latest Predictions JSON]
    L --> M[Streamlit Dashboard]
    B --> M
```

## Dataset

The project uses the Beijing Multi-Site Air-Quality dataset
from the UCI Machine Learning Repository.

- 420,768 hourly observations
- 12 monitoring stations
- Period: March 2013 to February 2017
- Pollution and meteorological measurements
- Target: PM2.5 concentration one hour ahead

Source:
https://archive.ics.uci.edu/dataset/501/beijing+multi+site+air+quality+data

### Input Features

| Feature | Description |
|---|---|
| PM2.5 | Fine particulate matter concentration |
| PM10 | Particulate matter concentration |
| TEMP | Air temperature |
| HUM | Relative humidity |

### Data Preprocessing

- Missing-value handling using limited forward filling.
- Humidity calculation from temperature and dew point.
- Chronological train, validation and test splits.
- Feature normalization based on training data.
- Spatial graph construction using station distances.
- Next-hour PM2.5 target generation.

## Multi-Agent System

The system contains four types of agents.

### ReplayClockAgent

- Controls the historical data replay.
- Sends synchronized cycle notifications to station agents.
- Advances the simulation every five seconds.

### StationAgent

- Represents an individual monitoring station.
- Reads local environmental measurements.
- Exchanges PM2.5 measurements with neighboring agents.
- Computes a local collaborative average.
- Sends environmental features to the coordinator.

### CoordinatorAgent

- Collects measurements from all active stations.
- Validates incoming messages.
- Detects duplicate and incomplete observations.
- Aggregates synchronized station measurements.
- Sends complete prediction requests to the PredictionAgent.

### PredictionAgent

- Communicates with FastAPI through HTTP.
- Validates API configuration and prediction responses.
- Requests next-hour PM2.5 predictions.
- Measures inference request latency.
- Exports measurements and predictions for the dashboard.

### Supported Configurations

| Configuration | Stations | Application Agents |
|---|---:|---:|
| 3st | 3 | 6 |
| 12st | 12 | 15 |

The application agent count excludes JADE internal agents.

## Graph Neural Network

The prediction system compares four approaches:

- Persistence baseline
- Individual MLP
- Standard Graph Convolutional Network (GCN)
- GCN with skip connections (GCN Skip)

The spatial graph represents monitoring stations as nodes
and neighboring relationships as edges.

The GCN Skip model combines local features with spatial
information from neighboring stations.

## Model Evaluation

Evaluation is performed on a chronological held-out test set.

Metrics:

- Mean Absolute Error (MAE)
- Root Mean Squared Error (RMSE)
- Coefficient of Determination (R²)

### Results — 12 Stations

Results for the deployed model weights:

| Model | MAE | RMSE | R² |
|---|---:|---:|---:|
| Persistence | 10.80 | 21.58 | 0.946 |
| Individual MLP | 10.77 | 21.28 | 0.947 |
| Standard GCN | 14.61 | 26.51 | 0.918 |
| GCN Skip | 10.56 | 20.58 | 0.951 |

MAE and RMSE are expressed in µg/m³.

The GCN Skip model achieves the best results among the
evaluated deployed models.

Detailed evaluation reports are available in `docs/`.

## REST API

FastAPI provides the communication interface between
the Java multi-agent system and the Python GNN models.

| Method | Endpoint | Description |
|---|---|---|
| GET | /health | API and model configuration |
| POST | /predict | Next-hour PM2.5 predictions |
| GET | /docs | Interactive API documentation |

The API validates station names, measurement ranges,
required features and model selection.

## Dashboard

The Streamlit dashboard provides five sections:

1. Pollution — historical pollution measurements.
2. Collaborative Network — station graph visualization.
3. GNN Predictions — measured versus predicted PM2.5.
4. Metrics — model performance comparison.
5. Live SMA Simulation — actual predictions produced by JADE.

The live simulation displays:

- Current simulation cycle
- Active station count
- GNN model
- HTTP request latency
- Current and predicted PM2.5 concentrations
- Detailed environmental measurements
- Simulation activity status

The PredictionAgent exports the latest results through
DashboardExporter into:

`dashboard/runtime/latest_predictions.json`

The dashboard automatically refreshes every two seconds.

Runtime files are excluded from Git version control.

The simulation replays historical observations and does not
represent live pollution measurements from Beijing.

## Technology Stack

| Technology | Purpose |
|---|---|
| Java 17 | Agent development |
| JADE 4.6.0 | Multi-agent platform |
| Maven | Java build and dependency management |
| FIPA-ACL | Agent communication |
| Python | Data processing and machine learning |
| PyTorch | Deep learning |
| PyTorch Geometric | Graph Neural Networks |
| Pandas / NumPy | Data processing |
| FastAPI / Uvicorn | REST API |
| Streamlit | Interactive dashboard |
| Plotly | Interactive charts |
| Jackson | Java JSON processing |
| Apache Commons CSV | Dataset loading |
| Pytest | Automated testing |
| Git / GitHub | Version control |

## Repository Structure

```text
air-quality-sma-gnn/
├── agents/
│   ├── src/
│   └── pom.xml
├── data/
│   ├── raw/
│   └── processed/
├── preprocessing/
├── gnn/
├── api/
├── dashboard/
│   ├── app.py
│   ├── live_monitor.py
│   ├── requirements.txt
│   └── README.md
├── models/
├── tests/
├── docs/
├── requirements.txt
├── .gitignore
└── README.md
```

## Installation

### Prerequisites

- Git
- Java JDK 17
- Apache Maven
- JADE 4.6.0
- Python 3.11 or later

The integrated application was tested on Windows 11
with Java 17 and Python 3.14.6.

Python 3.11 or 3.12 is recommended to reduce potential
dependency compatibility issues.

### 1. Clone the Repository

```cmd
git clone https://github.com/Ali9104/air-quality-sma-gnn.git
cd air-quality-sma-gnn
```

### 2. Create the Python Environment

```cmd
python -m venv .venv
.venv\Scripts\python.exe -m pip install --upgrade pip
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe -m pip install -r dashboard\requirements.txt
```

### 3. Install JADE

Download JADE 4.6.0 from:

https://jade.tilab.com/

Extract the JADE library and install its JAR into the local
Maven repository.

Replace the following JAR path with the actual location
of the JADE library on your computer.

```cmd
mvn install:install-file -Dfile="C:\JADE\jade-4.6.0.jar" -DgroupId=com.tilab.jade -DartifactId=jade -Dversion=4.6.0 -Dpackaging=jar
```

### 4. Build the Java Application

```cmd
mvn -f agents/pom.xml clean test
```

## Running the Complete System

Open three CMD terminals in the project root directory.

### Terminal 1 — Start FastAPI

```cmd
set "AIRQ_CONFIG=12st" && .venv\Scripts\python.exe -m uvicorn api.main:app --host 127.0.0.1 --port 8000
```

API documentation:

http://127.0.0.1:8000/docs

Health endpoint:

http://127.0.0.1:8000/health

### Terminal 2 — Start JADE

```cmd
mvn -f agents/pom.xml -Dairquality.config=12st exec:java
```

JADE starts the main container, station agents,
coordinator, prediction agent and replay clock.

### Terminal 3 — Start Streamlit

```cmd
.venv\Scripts\python.exe -m streamlit run dashboard\app.py
```

Dashboard:

http://localhost:8501

Select the 12-station configuration for historical analysis
and open the "Simulation SMA en direct" tab to observe
the integrated simulation.

### Running with Three Stations

Replace `12st` with `3st` in both the FastAPI and JADE
startup commands.

Both components must use the same configuration.

### Stopping the System

Press Ctrl+C in each terminal, preferably stopping
JADE before FastAPI and Streamlit.

## Testing

### Automated Python Tests

The existing automated tests use the three-station
configuration.

```cmd
set "AIRQ_CONFIG=3st" && .venv\Scripts\python.exe -m pytest -v
```

Latest regression test results:

- 31 passed
- 0 failed
- 202 dependency warnings
- Execution time: 6.07 seconds

### Java Build Verification

```cmd
mvn -f agents/pom.xml clean test
```

The Java application compiles successfully.

### Integration Testing

The complete 12-station system was manually validated:

- Historical dataset replay
- JADE agent communication
- Station measurement aggregation
- FastAPI prediction requests
- GNN inference
- JSON result export
- Automatic dashboard refresh
- Detection of stale simulation results

The automated Python test suite does not provide full
coverage of the Java agents or the 12-station integration.

## Troubleshooting

### HTTP 422 Errors

Verify that FastAPI and JADE use the same station
configuration.

### Automated Tests Fail with 12 Stations

Set AIRQ_CONFIG to 3st before running pytest.

### Dashboard Shows No Recent Update

Verify that JADE and FastAPI are running and that
the runtime JSON file is being updated.

### JADE Dependency Not Found

Verify that the JADE 4.6.0 JAR has been installed
in the local Maven repository.

### High Memory Usage

Avoid monitoring all agents simultaneously with the
JADE Sniffer during extended simulations.

## Limitations

- The system replays historical data rather than receiving
  real-time sensor measurements.
- Incomplete synchronized observations are skipped.
- The live dashboard displays the latest prediction snapshot.
- The architecture uses a centralized coordinator and
  a centralized GNN inference service.
- The historical replay is a functional demonstration,
  not an independent scientific evaluation.
- Extended stability and scalability testing remain
  possible future improvements.

## Git Workflow

| Branch | Purpose |
|---|---|
| main | Stable integrated version |
| integration | Component integration and validation |
| feature_ali_jade | Multi-agent development |
| feature_souhail_data | Data preprocessing |
| feature_youssef_gnn | GNN and API development |

## Project Roadmap

- [x] Repository initialization
- [x] Dataset acquisition
- [x] Data preprocessing
- [x] Graph construction
- [x] JADE agent implementation
- [x] FIPA-ACL communication
- [x] GNN training and evaluation
- [x] REST API development
- [x] Dashboard development
- [x] System integration
- [x] Live simulation visualization
- [x] Functional integration testing
- [x] Python regression testing
- [ ] Final scientific report
- [ ] Final presentation

## Project Status

The application is functional and integrated.

All major development components have been completed
and the end-to-end simulation has been demonstrated
with 12 monitoring stations.

## Acknowledgments

UCI Machine Learning Repository for providing the
Beijing Multi-Site Air-Quality dataset.

Developed as part of the Multi-Agent Systems module
of the Master's degree in Big Data, Artificial
Intelligence and Advanced Applications.
