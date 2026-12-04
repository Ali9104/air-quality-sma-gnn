
package com.airquality.agents;

import java.util.List;
import java.util.Map;

public final class AgentConfig {

    // Configuration JADE
    public static final String MAIN_PORT = "1100";
    public static final boolean GUI_ENABLED = true;

    // Noms des agents
    public static final String COORDINATOR_NAME = "Coordinator";
    public static final String PREDICTION_NAME = "Prediction";

    // Configuration temporelle
    public static final long MEASUREMENT_INTERVAL_MS = 5000L;
    public static final long CYCLE_TIMEOUT_MS = 15000L;
    public static final long CLEANUP_INTERVAL_MS = 5000L;

    // Ontologies des messages ACL
    public static final String ONTOLOGY_STATION_MEASUREMENT =
            "station-measurement";

    public static final String ONTOLOGY_NEIGHBOR_MEASUREMENT =
            "neighbor-measurement";

    public static final String ONTOLOGY_PREDICTION_REQUEST =
            "prediction-request";

    public static final String ONTOLOGY_PREDICTION_RESULT =
            "prediction-result";

    // Ordre des caracteristiques
    public static final int FEATURE_COUNT = 4;

    public static final int PM25_INDEX = 0;
    public static final int PM10_INDEX = 1;
    public static final int TEMPERATURE_INDEX = 2;
    public static final int HUMIDITY_INDEX = 3;

    // Stations disponibles
    public static final List<String> STATIONS = List.of(
            "Aotizhongxin",
            "Changping",
            "Dingling"
    );

    // Graphe temporaire des stations
    public static final Map<String, List<String>> NEIGHBORS =
            Map.of(
                "Aotizhongxin", List.of("Changping"),

                "Changping", List.of(
                    "Aotizhongxin",
                    "Dingling"
                ),

                "Dingling", List.of("Changping")
            );

    public static final int EXPECTED_STATIONS = STATIONS.size();

    private AgentConfig() {
        // Classe utilitaire non instanciable
    }

    public static boolean isKnownStation(String station) {
        return STATIONS.contains(station);
    }

    public static List<String> getNeighbors(String station) {
        return NEIGHBORS.getOrDefault(station, List.of());
    }

    public static boolean isNeighbor(String station, String neighbor) {
        return getNeighbors(station).contains(neighbor);
    }

    public static boolean isValidMeasurement(double[] data) {

        if (data == null || data.length != FEATURE_COUNT) {
            return false;
        }

        for (double value : data) {
            if (!Double.isFinite(value)) {
                return false;
            }
        }

        return data[PM25_INDEX] >= 0
                && data[PM10_INDEX] >= 0
                && data[HUMIDITY_INDEX] >= 0
                && data[HUMIDITY_INDEX] <= 100;
    }

    public static boolean isValidPm25(double value) {
        return Double.isFinite(value) && value >= 0;
    }
}
