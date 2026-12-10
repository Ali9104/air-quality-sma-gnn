package com.airquality.agents;

import com.fasterxml.jackson.databind.JsonNode;
import com.fasterxml.jackson.databind.ObjectMapper;
import com.fasterxml.jackson.databind.node.ArrayNode;
import com.fasterxml.jackson.databind.node.ObjectNode;

import java.io.IOException;
import java.net.URI;
import java.net.http.HttpClient;
import java.net.http.HttpRequest;
import java.net.http.HttpResponse;
import java.time.Duration;
import java.util.Collections;
import java.util.LinkedHashMap;
import java.util.Map;

public final class PredictionClient {

    private static final String DEFAULT_API_URL =
            "http://127.0.0.1:8000";

    private static final String MODEL = "gcn_skip";

    private static final Duration CONNECT_TIMEOUT =
            Duration.ofSeconds(2);

    private static final Duration REQUEST_TIMEOUT =
            Duration.ofSeconds(4);

    private final HttpClient httpClient;
    private final ObjectMapper mapper;

    private final URI predictUri;
    private final URI healthUri;

    public PredictionClient() {

        this(System.getProperty(
                "airquality.api.url",
                DEFAULT_API_URL
        ));
    }

    public PredictionClient(String baseUrl) {

        if (baseUrl == null || baseUrl.isBlank()) {
            throw new IllegalArgumentException("URL API invalide.");
        }

        String normalizedUrl =
                baseUrl.replaceAll("/+$", "");

        predictUri = URI.create(normalizedUrl + "/predict");
        healthUri = URI.create(normalizedUrl + "/health");

        mapper = new ObjectMapper();

        httpClient = HttpClient.newBuilder()
                .connectTimeout(CONNECT_TIMEOUT)
                .build();
    }

    // ==========================================
    // RESULTAT DE PREDICTION
    // ==========================================

    public record PredictionResult(
            long cycle,
            String model,
            int horizonHours,
            String unit,
            Map<String, Double> predictions
    ) {

        public PredictionResult {

            predictions = Collections.unmodifiableMap(
                    new LinkedHashMap<>(predictions)
            );
        }
    }

    // ==========================================
    // VERIFICATION DE L'API
    // ==========================================

    public void checkHealth()
            throws IOException, InterruptedException {

        HttpRequest request = HttpRequest.newBuilder()
                .uri(healthUri)
                .timeout(REQUEST_TIMEOUT)
                .header("Accept", "application/json")
                .GET()
                .build();

        JsonNode response = execute(request);

        if (!"ok".equals(response.path("status").asText())
                || !response.path("model_loaded").asBoolean()) {

            throw new IOException(
                    "API indisponible ou modele non charge."
            );
        }

        if (!AgentConfig.CONFIG.equals(
                response.path("config").asText())) {

            throw new IOException(
                    "Configuration GNN incompatible : "
                    + AgentConfig.CONFIG + " attendue."
            );
        }
        JsonNode stations = response.path("stations");

        if (!stations.isArray()
                || stations.size() != AgentConfig.EXPECTED_STATIONS) {

            throw new IOException(
                    "Nombre de stations API incompatible."
            );
        }

        for (int i = 0; i < AgentConfig.STATIONS.size(); i++) {

            if (!AgentConfig.STATIONS.get(i).equals(
                    stations.get(i).asText())) {

                throw new IOException(
                        "Ordre des stations API incompatible."
                );
            }
        }

        String[] expectedFeatures = {
                "pm25", "pm10", "temperature", "humidity"
        };

        JsonNode features = response.path("features");

        if (!features.isArray()
                || features.size() != expectedFeatures.length) {

            throw new IOException(
                    "Caracteristiques API incompatibles."
            );
        }

        for (int i = 0; i < expectedFeatures.length; i++) {

            if (!expectedFeatures[i].equals(
                    features.get(i).asText())) {

                throw new IOException(
                        "Ordre des caracteristiques incompatible."
                );
            }
        }

        boolean modelAvailable = false;

        for (JsonNode model : response.path("available_models")) {

            if (MODEL.equals(model.asText())) {
                modelAvailable = true;
                break;
            }
        }

        if (!modelAvailable) {

            throw new IOException(
                    "Modele indisponible : " + MODEL
            );
        }
    }

    // ==========================================
    // REQUETE DE PREDICTION
    // ==========================================

    public PredictionResult predict(
            long cycle,
            Map<String, double[]> measurements
    ) throws IOException, InterruptedException {

        if (cycle <= 0) {

            throw new IllegalArgumentException(
                    "Numero de cycle invalide."
            );
        }

        ObjectNode payload = buildPayload(
                cycle,
                measurements
        );

        HttpRequest request = HttpRequest.newBuilder()
                .uri(predictUri)
                .timeout(REQUEST_TIMEOUT)
                .header("Content-Type", "application/json")
                .header("Accept", "application/json")
                .POST(HttpRequest.BodyPublishers.ofString(
                        mapper.writeValueAsString(payload)
                ))
                .build();

        JsonNode response = execute(request);

        return parsePredictionResponse(cycle, response);
    }

    // ==========================================
    // CONSTRUCTION DU JSON
    // ==========================================

    private ObjectNode buildPayload(
            long cycle,
            Map<String, double[]> measurements
    ) {

        if (measurements == null
                || measurements.size()
                    != AgentConfig.EXPECTED_STATIONS
                || !measurements.keySet().containsAll(
                        AgentConfig.STATIONS)) {

            throw new IllegalArgumentException(
                    "Ensemble de stations incomplet ou invalide."
            );
        }

        ObjectNode payload = mapper.createObjectNode();

        payload.put("cycle", cycle);
        payload.put("model", MODEL);

        ArrayNode stations = payload.putArray("stations");

        for (String station : AgentConfig.STATIONS) {

            double[] data = measurements.get(station);

            if (data == null
                    || !AgentConfig.isValidMeasurement(data)) {

                throw new IllegalArgumentException(
                        "Mesures invalides : " + station
                );
            }

            double pm25 = data[AgentConfig.PM25_INDEX];
            double pm10 = data[AgentConfig.PM10_INDEX];
            double temperature =
                    data[AgentConfig.TEMPERATURE_INDEX];
            double humidity =
                    data[AgentConfig.HUMIDITY_INDEX];

            // Validation selon le contrat FastAPI.
            new DatasetLoader.Measurement(
                    pm25,
                    pm10,
                    temperature,
                    humidity
            );

            ObjectNode item = stations.addObject();

            item.put("name", station);
            item.put("pm25", pm25);
            item.put("pm10", pm10);
            item.put("temperature", temperature);
            item.put("humidity", humidity);
        }

        return payload;
    }

    // ==========================================
    // EXECUTION HTTP
    // ==========================================

    private JsonNode execute(HttpRequest request)
            throws IOException, InterruptedException {

        HttpResponse<String> response = httpClient.send(
                request,
                HttpResponse.BodyHandlers.ofString()
        );

        if (response.statusCode() != 200) {

            String body = response.body();

            if (body.length() > 500) {
                body = body.substring(0, 500);
            }

            throw new IOException(
                    "Erreur FastAPI HTTP "
                            + response.statusCode()
                            + " : " + body
            );
        }

        JsonNode json = mapper.readTree(response.body());

        if (json == null || !json.isObject()) {

            throw new IOException(
                    "Reponse JSON FastAPI invalide."
            );
        }

        return json;
    }

    // ==========================================
    // VALIDATION DE LA REPONSE GNN
    // ==========================================

    private PredictionResult parsePredictionResponse(
            long expectedCycle,
            JsonNode response
    ) throws IOException {

        JsonNode cycleNode = response.path("cycle");

        if (!cycleNode.isIntegralNumber()
                || !cycleNode.canConvertToLong()
                || cycleNode.asLong() != expectedCycle) {

            throw new IOException(
                    "Cycle de prediction incoherent."
            );
        }

        String model = response.path("model").asText();

        if (!MODEL.equals(model)) {

            throw new IOException(
                    "Modele retourne incorrect : " + model
            );
        }

        JsonNode horizonNode = response.path("horizon_hours");

        if (!horizonNode.isIntegralNumber()
                || horizonNode.asLong() != 1) {

            throw new IOException(
                    "Horizon de prediction incorrect."
            );
        }

        String unit = response.path("unit").asText();

        if (!"ug/m3".equals(unit)) {

            throw new IOException(
                    "Unite de prediction incorrecte."
            );
        }

        JsonNode predictionsNode =
                response.path("predictions");

        if (!predictionsNode.isArray()
                || predictionsNode.size()
                    != AgentConfig.EXPECTED_STATIONS) {

            throw new IOException(
                    "Nombre de predictions incorrect."
            );
        }

        Map<String, Double> predictions =
                new LinkedHashMap<>();

        for (JsonNode item : predictionsNode) {

            String station = item.path("station").asText();

            if (!AgentConfig.isKnownStation(station)
                    || predictions.containsKey(station)) {

                throw new IOException(
                        "Station inconnue ou dupliquee : "
                                + station
                );
            }

            JsonNode value = item.path("pm25_next_hour");

            if (!value.isNumber()) {

                throw new IOException(
                        "Prediction non numerique : " + station
                );
            }

            double pm25 = value.asDouble();

            if (!Double.isFinite(pm25) || pm25 < 0) {

                throw new IOException(
                        "Prediction PM2.5 invalide : " + station
                );
            }

            predictions.put(station, pm25);
        }

        Map<String, Double> orderedPredictions =
                new LinkedHashMap<>();

        for (String station : AgentConfig.STATIONS) {

            if (!predictions.containsKey(station)) {

                throw new IOException(
                        "Prediction manquante : " + station
                );
            }

            orderedPredictions.put(
                    station,
                    predictions.get(station)
            );
        }

        return new PredictionResult(
                expectedCycle,
                model,
                1,
                unit,
                orderedPredictions
        );
    }
}