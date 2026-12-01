\# Collaborative Air Quality Prediction — SMA \& GNN



!\[Java](https://img.shields.io/badge/Java-17-orange)

!\[Python](https://img.shields.io/badge/Python-3.11%2B-blue)

!\[JADE](https://img.shields.io/badge/JADE-4.6.0-green)

!\[PyTorch](https://img.shields.io/badge/PyTorch-GNN-red)

!\[Status](https://img.shields.io/badge/Status-In%20Development-yellow)



\## Overview



This academic project aims to develop a collaborative air quality

prediction system combining Multi-Agent Systems (MAS) and Graph

Neural Networks (GNN).



The system models air quality monitoring stations as autonomous

agents that exchange environmental information and collaborate

to predict future PM2.5 concentrations.



\## Academic Context



\- Master's degree: Big Data, Artificial Intelligence and Advanced Applications

\- Module: Multi-Agent Systems

\- Academic year: 2026–2027

\- Group: 6



\## Team Members



| Member | Responsibility |

|---|---|

| Ali Nouar | Multi-Agent Systems, JADE and integration |

| Souhail El Bettachi | Data preprocessing and graph construction |

| Youssef Benayed | GNN development, evaluation and REST API |

| Mohamed Bakkouri | Dashboard and data visualization |



\## Objectives



\- Process real-world air quality and meteorological data.

\- Model monitoring stations as autonomous JADE agents.

\- Implement collaborative communication using FIPA-ACL.

\- Represent spatial relationships between stations as a graph.

\- Train a Graph Convolutional Network (GCN).

\- Predict PM2.5 concentrations one hour ahead.

\- Compare individual and collaborative prediction approaches.

\- Visualize predictions and model performance.



\## System Architecture



```mermaid

flowchart TD

&#x20;   A\[Air Quality Dataset] --> B\[Data Preprocessing]

&#x20;   B --> C\[Graph Construction]

&#x20;   B --> D\[JADE Station Agents]

&#x20;   D <--> E\[Coordinator Agent]

&#x20;   E <--> F\[Prediction Agent]

&#x20;   F <--> G\[FastAPI REST API]

&#x20;   C --> H\[GNN Model]

&#x20;   G <--> H

&#x20;   F --> I\[Prediction Results]

&#x20;   I --> J\[Streamlit Dashboard]

```



\## Dataset



The project will use the Beijing Multi-Site Air-Quality dataset

from the UCI Machine Learning Repository.



\- 420,768 hourly observations

\- 12 monitoring stations

\- Period: March 2013 – February 2017

\- Air pollution and meteorological measurements

\- Target variable: PM2.5 concentration



Source:

https://archive.ics.uci.edu/dataset/501/beijing+multi+site+air+quality+data



\## Technology Stack



| Technology | Purpose |

|---|---|

| Java 17 | Agent development |

| JADE 4.6.0 | Multi-agent platform |

| Maven | Java dependency management |

| FIPA-ACL | Agent communication |

| Python | Data processing and machine learning |

| PyTorch | Deep learning |

| PyTorch Geometric | Graph Neural Networks |

| Pandas / NumPy | Data preprocessing |

| Scikit-learn | Baseline models and evaluation |

| FastAPI | Java-Python communication |

| Streamlit | Interactive dashboard |

| NetworkX | Graph visualization |

| Git / GitHub | Version control and collaboration |



\## Planned Repository Structure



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

├── models/

├── tests/

├── docs/

├── requirements.txt

├── .gitignore

└── README.md

```



\## Multi-Agent System



The proposed system consists of three types of agents:



\### StationAgent



\- Represents an air quality monitoring station.

\- Collects local environmental measurements.

\- Exchanges information with neighboring agents.

\- Receives and processes prediction results.



\### CoordinatorAgent



\- Coordinates station agents.

\- Synchronizes environmental observations.

\- Aggregates information for collaborative prediction.



\### PredictionAgent



\- Communicates with the GNN REST API.

\- Requests air quality predictions.

\- Distributes prediction results to station agents.



\## Graph Neural Network



The proposed GNN architecture is based on a Graph

Convolutional Network (GCN).



\- Nodes: air quality monitoring stations.

\- Edges: relationships between stations.

\- Node features: pollution and meteorological measurements.

\- Output: next-hour PM2.5 predictions.



\## Model Evaluation



The collaborative GNN approach will be compared against

an individual prediction baseline.



Evaluation metrics:



\- Mean Absolute Error (MAE)

\- Root Mean Squared Error (RMSE)

\- Coefficient of Determination (R²)



Training, validation and test sets will be separated

chronologically to prevent data leakage.



\## Git Workflow



| Branch | Owner |

|---|---|

| `main` | Stable integrated version |

| `feature\_ali\_jade` | Ali |

| `feature\_souhail\_data` | Souhail |

| `feature\_youssef\_gnn` | Youssef |

| `feature\_mohamed\_dashboard` | Mohamed |



Each member works on their assigned branch.

Changes are integrated into `main` through pull requests.



\## Project Roadmap



\- \[ ] Repository initialization

\- \[ ] Dataset acquisition

\- \[ ] Data preprocessing

\- \[ ] Graph construction

\- \[ ] JADE agent implementation

\- \[ ] FIPA-ACL communication

\- \[ ] GNN training and evaluation

\- \[ ] REST API development

\- \[ ] Dashboard development

\- \[ ] System integration

\- \[ ] Functional testing

\- \[ ] Scientific report

\- \[ ] Final presentation



\## Installation and Usage



Installation and execution instructions will be added

as the project components become available.



\## Project Status



Currently under development.



\## Acknowledgments



UCI Machine Learning Repository for providing the

Beijing Multi-Site Air-Quality dataset.



Developed as part of an academic research project.



