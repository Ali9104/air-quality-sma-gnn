package com.airquality.agents;

import java.util.List;
import java.util.Map;

public final class AgentConfig {

    // Configuration JADE
    public static final String MAIN_PORT = "1100";
    public static final boolean GUI_ENABLED = true;

    // Configuration du reseau : 3st ou 12st
    public static final String CONFIG = resolveConfig();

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

    // ==========================================
    // CONFIGURATION A 3 STATIONS
    // ==========================================

    private static final List<String> STATIONS_3 = List.of(
            "Aotizhongxin",
            "Changping",
            "Dingling"
    );

    private static final Map<String, List<String>> NEIGHBORS_3 =
            Map.of(
                "Aotizhongxin", List.of("Changping"),

                "Changping", List.of(
                    "Aotizhongxin",
                    "Dingling"
                ),

                "Dingling", List.of("Changping")
            );

    // ==========================================
    // CONFIGURATION A 12 STATIONS
    // ==========================================

    private static final List<String> STATIONS_12 = List.of(
            "Aotizhongxin",
            "Changping",
            "Dingling",
            "Dongsi",
            "Guanyuan",
            "Gucheng",
            "Huairou",
            "Nongzhanguan",
            "Shunyi",
            "Tiantan",
            "Wanliu",
            "Wanshouxigong"
    );

    // Graphe issu de adjacency_matrix.csv
    private static final Map<String, List<String>> NEIGHBORS_12 =
            Map.ofEntries(

                Map.entry("Aotizhongxin", List.of(
                    "Changping",
                    "Dongsi",
                    "Guanyuan",
                    "Nongzhanguan",
                    "Shunyi",
                    "Wanliu"
                )),

                Map.entry("Changping", List.of(
                    "Aotizhongxin",
                    "Dingling",
                    "Huairou",
                    "Wanliu"
                )),

                Map.entry("Dingling", List.of(
                    "Changping",
                    "Huairou",
                    "Wanliu"
                )),

                Map.entry("Dongsi", List.of(
                    "Aotizhongxin",
                    "Guanyuan",
                    "Nongzhanguan",
                    "Tiantan",
                    "Wanshouxigong"
                )),

                Map.entry("Guanyuan", List.of(
                    "Aotizhongxin",
                    "Dongsi",
                    "Gucheng",
                    "Tiantan",
                    "Wanliu",
                    "Wanshouxigong"
                )),

                Map.entry("Gucheng", List.of(
                    "Guanyuan",
                    "Wanliu",
                    "Wanshouxigong"
                )),

                Map.entry("Huairou", List.of(
                    "Changping",
                    "Dingling",
                    "Shunyi"
                )),

                Map.entry("Nongzhanguan", List.of(
                    "Aotizhongxin",
                    "Dongsi",
                    "Shunyi",
                    "Tiantan"
                )),

                Map.entry("Shunyi", List.of(
                    "Aotizhongxin",
                    "Huairou",
                    "Nongzhanguan"
                )),

                Map.entry("Tiantan", List.of(
                    "Dongsi",
                    "Guanyuan",
                    "Nongzhanguan",
                    "Wanshouxigong"
                )),

                Map.entry("Wanliu", List.of(
                    "Aotizhongxin",
                    "Changping",
                    "Dingling",
                    "Guanyuan",
                    "Gucheng"
                )),

                Map.entry("Wanshouxigong", List.of(
                    "Dongsi",
                    "Guanyuan",
                    "Gucheng",
                    "Tiantan"
                ))
            );

    // ==========================================
    // CONFIGURATION ACTIVE
    // ==========================================

    public static final List<String> STATIONS =
            CONFIG.equals("3st") ? STATIONS_3 : STATIONS_12;

    public static final Map<String, List<String>> NEIGHBORS =
            CONFIG.equals("3st") ? NEIGHBORS_3 : NEIGHBORS_12;

    public static final int EXPECTED_STATIONS = STATIONS.size();

    static {
        validateGraph();
    }

    private AgentConfig() {
        // Classe utilitaire non instanciable
    }

    private static String resolveConfig() {

        String config = System.getProperty("airquality.config");

        if (config == null || config.isBlank()) {
            config = System.getenv("AIRQ_CONFIG");
        }

        if (config == null || config.isBlank()) {
            config = "12st";
        }

        config = config.trim();

        if (!config.equals("3st") && !config.equals("12st")) {

            throw new IllegalArgumentException(
                    "Configuration inconnue : " + config
                    + " | Configurations autorisees : 3st, 12st"
            );
        }

        return config;
    }

    // ==========================================
    // VALIDATION DU GRAPHE
    // ==========================================

    private static void validateGraph() {

        if (NEIGHBORS.size() != STATIONS.size()
                || !NEIGHBORS.keySet().containsAll(STATIONS)) {

            throw new IllegalStateException(
                    "Graphe incompatible avec les stations."
            );
        }

        for (String station : STATIONS) {

            List<String> neighbors = NEIGHBORS.get(station);

            if (neighbors == null || neighbors.isEmpty()) {

                throw new IllegalStateException(
                        "Station sans voisin : " + station
                );
            }

            if (neighbors.stream().distinct().count()
                    != neighbors.size()) {

                throw new IllegalStateException(
                        "Voisins dupliques : " + station
                );
            }

            for (String neighbor : neighbors) {

                if (!STATIONS.contains(neighbor)
                        || station.equals(neighbor)) {

                    throw new IllegalStateException(
                            "Voisin invalide : "
                            + station + " -> " + neighbor
                    );
                }

                if (!NEIGHBORS.get(neighbor).contains(station)) {

                    throw new IllegalStateException(
                            "Graphe non symetrique : "
                            + station + " -> " + neighbor
                    );
                }
            }
        }
    }

    // ==========================================
    // METHODES UTILITAIRES
    // ==========================================

    public static boolean isKnownStation(String station) {

        return station != null && STATIONS.contains(station);
    }

    public static List<String> getNeighbors(String station) {

        if (station == null) {
            return List.of();
        }

        return NEIGHBORS.getOrDefault(station, List.of());
    }

    public static boolean isNeighbor(
            String station,
            String neighbor
    ) {

        return neighbor != null
                && getNeighbors(station).contains(neighbor);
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