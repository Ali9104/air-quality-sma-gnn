package com.airquality.agents;

import com.fasterxml.jackson.databind.ObjectMapper;
import com.fasterxml.jackson.databind.SerializationFeature;

import java.io.IOException;
import java.nio.file.AtomicMoveNotSupportedException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.StandardCopyOption;
import java.time.Instant;
import java.time.LocalDateTime;
import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.UUID;

public final class DashboardExporter {

    private final ObjectMapper mapper;
    private final Path outputDirectory;
    private final Path outputFile;
    private final String sessionId;

    public DashboardExporter() throws IOException {

        mapper = new ObjectMapper()
                .enable(SerializationFeature.INDENT_OUTPUT);

        sessionId = UUID.randomUUID().toString();

        outputDirectory = resolveOutputDirectory();

        Files.createDirectories(outputDirectory);

        outputFile = outputDirectory.resolve(
                "latest_predictions.json"
        );

        writeSnapshot(Map.of(
                "session_id", sessionId,
                "status", "waiting",
                "config", AgentConfig.CONFIG,
                "updated_at", Instant.now().toString()
        ));
    }

    // ==========================================
    // EXPORT DES RESULTATS
    // ==========================================

    public synchronized void export(
            LocalDateTime timestamp,
            Map<String, double[]> measurements,
            PredictionClient.PredictionResult result,
            double latencyMs
    ) throws IOException {

        List<Map<String, Object>> stations =
                new ArrayList<>();

        for (String station : AgentConfig.STATIONS) {

            double[] values = measurements.get(station);

            Map<String, Object> stationData =
                    new LinkedHashMap<>();

            stationData.put("station", station);

            stationData.put(
                    "pm25",
                    values[AgentConfig.PM25_INDEX]
            );

            stationData.put(
                    "pm10",
                    values[AgentConfig.PM10_INDEX]
            );

            stationData.put(
                    "temperature",
                    values[AgentConfig.TEMPERATURE_INDEX]
            );

            stationData.put(
                    "humidity",
                    values[AgentConfig.HUMIDITY_INDEX]
            );

            stationData.put(
                    "pm25_next_hour",
                    result.predictions().get(station)
            );

            stations.add(stationData);
        }

        Map<String, Object> snapshot =
                new LinkedHashMap<>();

        snapshot.put("session_id", sessionId);
        snapshot.put("status", "running");
        snapshot.put("cycle", result.cycle());
        snapshot.put("config", AgentConfig.CONFIG);
        snapshot.put("model", result.model());
        snapshot.put("unit", result.unit());

        snapshot.put(
                "timestamp",
                timestamp.toString()
        );

        snapshot.put(
                "prediction_timestamp",
                timestamp.plusHours(
                        result.horizonHours()
                ).toString()
        );

        snapshot.put(
                "horizon_hours",
                result.horizonHours()
        );

        snapshot.put(
                "updated_at",
                Instant.now().toString()
        );

        snapshot.put("latency_ms", latencyMs);
        snapshot.put("station_count", stations.size());
        snapshot.put("stations", stations);

        writeSnapshot(snapshot);
    }

    // ==========================================
    // ECRITURE SECURISEE DU JSON
    // ==========================================

    private void writeSnapshot(
            Map<String, Object> snapshot
    ) throws IOException {

        Path temporaryFile = Files.createTempFile(
                outputDirectory,
                "predictions-",
                ".tmp"
        );

        try {

            mapper.writeValue(
                    temporaryFile.toFile(),
                    snapshot
            );

            try {

                Files.move(
                        temporaryFile,
                        outputFile,
                        StandardCopyOption.REPLACE_EXISTING,
                        StandardCopyOption.ATOMIC_MOVE
                );

            } catch (AtomicMoveNotSupportedException e) {

                Files.move(
                        temporaryFile,
                        outputFile,
                        StandardCopyOption.REPLACE_EXISTING
                );
            }

        } finally {

            Files.deleteIfExists(temporaryFile);
        }
    }

    // ==========================================
    // LOCALISATION DU DASHBOARD
    // ==========================================

    private static Path resolveOutputDirectory()
            throws IOException {

        Path[] candidates = {

                Path.of("dashboard"),

                Path.of("..", "dashboard")
        };

        for (Path candidate : candidates) {

            Path absolutePath =
                    candidate.toAbsolutePath().normalize();

            if (Files.isRegularFile(
                    absolutePath.resolve("app.py"))) {

                return absolutePath.resolve("runtime");
            }
        }

        throw new IOException(
                "Dossier dashboard introuvable."
        );
    }

    public Path getOutputFile() {
        return outputFile;
    }
}