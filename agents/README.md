

\# JADE Multi-Agent System



\## 1. Overview



This module implements the Multi-Agent System (MAS) component of the Collaborative Air Quality Prediction project.



It uses the JADE framework to simulate air quality monitoring stations, enable communication between neighboring stations, aggregate environmental measurements, and prepare structured input data for a Graph Neural Network (GNN).



\## 2. Technology Stack



\- Java 17

\- JADE 4.6.0

\- Apache Maven

\- FIPA ACL messaging

\- Java Logging API

\- Eclipse IDE

\- Git and GitHub



\## 3. System Architecture



The current prototype consists of five application agents:



\- Aotizhongxin Station Agent

\- Changping Station Agent

\- Dingling Station Agent

\- Coordinator Agent

\- Prediction Agent



The monitoring stations communicate according to the following graph topology:



&#x20;   Aotizhongxin <--> Changping <--> Dingling



Each station also sends its measurements to the Coordinator Agent.



&#x20;   Station Agents

&#x20;         |

&#x20;         v

&#x20;   Coordinator Agent

&#x20;         |

&#x20;         v

&#x20;   Prediction Agent

&#x20;         |

&#x20;         v

&#x20;   FastAPI / GNN (planned integration)



\## 4. Project Structure



&#x20;   agents/

&#x20;   |-- pom.xml

&#x20;   |-- README.md

&#x20;   |-- src/

&#x20;       |-- main/

&#x20;           |-- java/

&#x20;               |-- com/airquality/agents/

&#x20;                   |-- AgentConfig.java

&#x20;                   |-- Main.java

&#x20;                   |-- StationAgent.java

&#x20;                   |-- CoordinatorAgent.java

&#x20;                   |-- PredictionAgent.java

&#x20;                   |-- TestAgent.java

&#x20;                   |-- TestStationAgent.java



\## 5. Agent Responsibilities



\### 5.1 StationAgent



Each StationAgent represents an air quality monitoring station.



Responsibilities:



\- Generate simulated environmental measurements.

\- Send local measurements to the Coordinator Agent.

\- Exchange PM2.5 measurements with neighboring stations.

\- Calculate collaborative PM2.5 averages.

\- Validate incoming messages and their senders.

\- Detect duplicate and outdated measurements.

\- Manage incomplete measurement cycles.



Each station currently generates four environmental features:



| Feature | Description | Unit |

|---------|-------------|------|

| PM2.5 | Fine particulate matter | ug/m3 |

| PM10 | Particulate matter | ug/m3 |

| Temperature | Air temperature | Celsius |

| Humidity | Relative humidity | % |



The collaborative average is calculated using the local PM2.5

measurement and the measurements received from neighboring stations.



\### 5.2 CoordinatorAgent



The Coordinator Agent manages centralized data aggregation.



Responsibilities:



\- Receive measurements from registered stations.

\- Validate message formats and measurement values.

\- Reject unknown senders.

\- Prevent duplicate measurements.

\- Group measurements by cycle identifier.

\- Detect missing stations.

\- Discard expired or superseded cycles.

\- Calculate the global PM2.5 average.

\- Forward complete measurement cycles to the Prediction Agent.



Incomplete cycles are not forwarded for prediction.



\### 5.3 PredictionAgent



The Prediction Agent prepares environmental data for GNN integration.



Responsibilities:



\- Receive complete measurement cycles.

\- Verify the identity of the sender.

\- Validate station names and environmental features.

\- Reject duplicate or outdated cycles.

\- Preserve a consistent station ordering.

\- Construct the GNN input feature matrix.



The current prototype produces a 3 x 4 matrix:



&#x20;   \[

&#x20;     \[PM2.5, PM10, Temperature, Humidity],

&#x20;     \[PM2.5, PM10, Temperature, Humidity],

&#x20;     \[PM2.5, PM10, Temperature, Humidity]

&#x20;   ]



Rows represent monitoring stations.

Columns represent environmental features.



The station order is:



1\. Aotizhongxin

2\. Changping

3\. Dingling



The current implementation prepares input data but does not

yet perform GNN inference.



\### 5.4 AgentConfig



AgentConfig centralizes the configuration of the MAS.



It defines:



\- Agent names.

\- Monitoring stations.

\- Graph topology.

\- Communication ontologies.

\- Measurement intervals.

\- Cycle timeout duration.

\- Feature ordering.

\- Measurement validation rules.



\### 5.5 Main



Main initializes the JADE platform, creates the main container,

and starts all application agents.



\## 6. Communication Protocol



Agents communicate asynchronously using FIPA ACL INFORM messages.



| Ontology | Sender | Receiver |

|----------|--------|----------|

| station-measurement | Station | Coordinator |

| neighbor-measurement | Station | Neighbor |

| prediction-request | Coordinator | Prediction |



\### Station Measurement



Format:



&#x20;   cycle,pm25,pm10,temperature,humidity



Example:



&#x20;   1,45.0,65.0,22.0,55.0



\### Neighbor Measurement



Format:



&#x20;   cycle,pm25



Example:



&#x20;   1,45.0



\### Prediction Request



Format:



&#x20;   cycle;station,pm25,pm10,temperature,humidity;...



Example:



&#x20;   1;Aotizhongxin,45,65,22,55;Changping,50,70,23,60;Dingling,40,60,21,50



Each message includes a conversation identifier:



&#x20;   cycle-1



This identifier associates messages with their corresponding

measurement cycle.



\## 7. Configuration



The default configuration is defined in AgentConfig.java.



| Parameter | Default value |

|-----------|---------------|

| JADE main port | 1100 |

| JADE GUI | Enabled |

| Number of stations | 3 |

| Measurement interval | 5 seconds |

| Cycle timeout | 15 seconds |

| Cleanup interval | 5 seconds |

| Features per station | 4 |



\## 8. Installation



\### Prerequisites



\- JDK 17 or later

\- Apache Maven

\- JADE 4.6.0 JAR

\- Eclipse IDE (optional)



Verify the Java and Maven installations:



&#x20;   java -version

&#x20;   mvn -version



\### Install JADE into the Local Maven Repository



The project uses JADE as a locally installed Maven dependency.



Obtain the JADE 4.6.0 JAR and execute:



&#x20;   mvn install:install-file -Dfile="PATH\_TO\_JADE\_JAR" -DgroupId=com.tilab.jade -DartifactId=jade -Dversion=4.6.0 -Dpackaging=jar



Replace PATH\_TO\_JADE\_JAR with the actual JAR file path.



\### Build the Project



From the repository root:



&#x20;   cd agents

&#x20;   mvn clean package



Expected result:



&#x20;   BUILD SUCCESS



\## 9. Running the Application



Using Eclipse:



1\. Import the agents directory as an existing Maven project.

2\. Wait for Maven dependencies to resolve.

3\. Open Main.java.

4\. Select Run As > Java Application.



The JADE Remote Monitoring Agent interface should open.



The console displays:



\- Station measurements.

\- Neighbor communication.

\- Collaborative PM2.5 averages.

\- Global PM2.5 averages.

\- Completed and expired cycles.

\- Prepared GNN feature matrices.

\- Validation warnings.



\## 10. Robustness Mechanisms



The implementation includes:



\- Sender validation.

\- Ontology-based message filtering.

\- Message format validation.

\- Numerical value validation.

\- Conversation identifier validation.

\- Duplicate measurement detection.

\- Outdated cycle rejection.

\- Missing station detection.

\- Timeout-based cleanup.

\- Incomplete cycle rejection.



Environmental measurements must contain finite numerical

values. PM2.5 and PM10 must be non-negative, and relative

humidity must be between 0 and 100 percent.



\## 11. Testing and Validation



The following manual integration tests were performed.



| Test | Result |

|------|--------|

| Maven compilation | Passed |

| Normal agent communication | Passed |

| Continuous measurement cycles | Passed |

| Collaborative averaging | Passed |

| Global data aggregation | Passed |

| GNN matrix preparation | Passed |

| Station failure simulation | Passed |

| Missing station detection | Passed |

| Cycle timeout management | Passed |

| Unknown station rejection | Passed |

| Unauthorized neighbor rejection | Passed |

| Unauthorized coordinator rejection | Passed |

| Negative PM2.5 rejection | Passed |

| Invalid humidity rejection | Passed |

| Non-numerical value rejection | Passed |

| NaN rejection | Passed |

| Incomplete message rejection | Passed |

| Invalid conversation ID rejection | Passed |

| Duplicate measurement handling | Observed |



Duplicate measurements were not counted twice during testing.

However, an explicit duplicate rejection log was not captured.



\### TestAgent



TestAgent sends messages from an unauthorized sender to verify

sender validation in the Station, Coordinator, and Prediction agents.



\### TestStationAgent



TestStationAgent temporarily replaces a registered monitoring

station and sends malformed, invalid, valid, and duplicate

measurements to the Coordinator Agent.



Both test agents are intended for manual testing and are not

started during normal application execution.



\## 12. Failure Handling



A station failure was simulated by terminating the Dingling agent

during normal execution.



Observed behavior:



\- Remaining stations continued generating measurements.

\- The Coordinator Agent detected incomplete cycles.

\- Missing stations were identified in the logs.

\- Expired cycles were discarded.

\- Incomplete data was not forwarded to the Prediction Agent.



Automatic station recovery is not currently implemented.



\## 13. Current Limitations



\- Environmental measurements are currently simulated.

\- The prototype uses three monitoring stations.

\- The graph topology is statically configured.

\- Measurement cycles use local agent counters.

\- Automatic agent recovery is not implemented.

\- GNN inference is not yet connected.

\- Tests are manual integration tests rather than an automated

&#x20; regression test suite.



\## 14. Future Integration



The next development phase includes:



\- Integration of the real air quality dataset.

\- Integration of the final station graph.

\- Timestamp-based measurement synchronization.

\- Connection to the FastAPI prediction service.

\- GNN feature preprocessing and normalization.

\- Retrieval of predicted PM2.5 concentrations.

\- Integration with the visualization dashboard.



The final GNN input format must be agreed upon with the

data preprocessing and GNN development components.



\## 15. Development Status



| Component | Status |

|-----------|--------|

| JADE platform | Implemented |

| Station agents | Implemented |

| Coordinator agent | Implemented |

| Prediction agent | Implemented |

| Collaborative communication | Implemented |

| Data validation | Implemented |

| Timeout management | Implemented |

| Manual robustness testing | Completed |

| Real dataset integration | Pending |

| FastAPI / GNN integration | Pending |

| Dashboard integration | Pending |



\## 16. Author



Ali Nouar



Master's Degree in Big Data, Artificial Intelligence

and Advanced Applications.



Academic project - Multi-Agent Systems.



