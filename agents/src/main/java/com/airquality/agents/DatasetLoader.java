package com.airquality.agents;

import org.apache.commons.csv.CSVFormat;
import org.apache.commons.csv.CSVParser;
import org.apache.commons.csv.CSVRecord;

import java.io.IOException;
import java.io.Reader;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.time.LocalDateTime;
import java.time.format.DateTimeFormatter;
import java.time.format.ResolverStyle;
import java.util.ArrayList;
import java.util.HashMap;
import java.util.HashSet;
import java.util.List;
import java.util.Map;
import java.util.Set;
import java.util.TreeMap;
import java.util.logging.Logger;

public final class DatasetLoader {

    private static final Logger LOGGER =
            Logger.getLogger(DatasetLoader.class.getName());

    private static final DateTimeFormatter TIMESTAMP_FORMAT =
            DateTimeFormatter.ofPattern("uuuu-MM-dd HH:mm:ss")
                    .withResolverStyle(ResolverStyle.STRICT);

    private static final List<String> REQUIRED_COLUMNS = List.of(
            "timestamp",
            "station",
            "PM2.5",
            "PM10",
            "TEMP",
            "HUM",
            "complete"
    );

    private final List<Frame> frames;

    private DatasetLoader(List<Frame> frames) {
        this.frames = List.copyOf(frames);
    }

    // Une mesure immuable pour une station.
    public record Measurement(
            double pm25,
            double pm10,
            double temperature,
            double humidity
    ) {

        public Measurement {

            if (!Double.isFinite(pm25)
                    || !Double.isFinite(pm10)
                    || !Double.isFinite(temperature)
                    || !Double.isFinite(humidity)
                    || pm25 < 0 || pm25 > 1000
                    || pm10 < 0 || pm10 > 1000
                    || temperature < -60 || temperature > 60
                    || humidity < 0 || humidity > 100) {

                throw new IllegalArgumentException(
                        "Mesures incompatibles avec FastAPI."
                );
            }
        }

        public double[] toArray() {

            double[] values =
                    new double[AgentConfig.FEATURE_COUNT];

            values[AgentConfig.PM25_INDEX] = pm25;
            values[AgentConfig.PM10_INDEX] = pm10;
            values[AgentConfig.TEMPERATURE_INDEX] = temperature;
            values[AgentConfig.HUMIDITY_INDEX] = humidity;

            return values;
        }
    }

    // Ensemble des mesures des stations au meme instant.
    public record Frame(
            LocalDateTime timestamp,
            Map<String, Measurement> measurements
    ) {

        public Frame {

            if (timestamp == null || measurements == null) {
                throw new IllegalArgumentException(
                        "Frame incomplet."
                );
            }

            if (!measurements.keySet().equals(
                    Set.copyOf(AgentConfig.STATIONS))) {

                throw new IllegalArgumentException(
                        "Ensemble de stations incorrect."
                );
            }

            measurements = Map.copyOf(measurements);
        }

        public Measurement getMeasurement(String station) {

            Measurement measurement = measurements.get(station);

            if (measurement == null) {

                throw new IllegalArgumentException(
                        "Station inconnue : " + station
                );
            }

            return measurement;
        }
    }

    // ==========================================
    // CHARGEMENT DU DATASET
    // ==========================================

    public static DatasetLoader load(Path path)
            throws IOException {

        Path absolutePath =
                path.toAbsolutePath().normalize();

        if (!Files.isRegularFile(absolutePath)
                || !Files.isReadable(absolutePath)) {

            throw new IOException(
                    "Dataset introuvable ou illisible : "
                            + absolutePath
            );
        }

        LOGGER.info("Chargement du dataset : " + absolutePath);

        Map<LocalDateTime, Map<String, Measurement>> grouped =
                new TreeMap<>();

        Map<LocalDateTime, Set<String>> seenStations =
                new HashMap<>();

        Set<LocalDateTime> rejectedTimestamps =
                new HashSet<>();

        long totalRows = 0;
        long selectedRows = 0;
        long invalidRows = 0;
        long duplicateRows = 0;

        CSVFormat format = CSVFormat.DEFAULT.builder()
                .setHeader()
                .setSkipHeaderRecord(true)
                .setIgnoreEmptyLines(true)
                .setTrim(true)
                .get();

        try (
                Reader reader = Files.newBufferedReader(
                        absolutePath,
                        StandardCharsets.UTF_8
                );

                CSVParser parser = format.parse(reader)
        ) {

            if (!parser.getHeaderMap().keySet()
                    .containsAll(REQUIRED_COLUMNS)) {

                throw new IOException(
                        "Colonnes CSV manquantes. Colonnes attendues : "
                                + REQUIRED_COLUMNS
                );
            }

            for (CSVRecord row : parser) {

                totalRows++;

                if (!row.isConsistent()) {

                    throw new IOException(
                            "Structure CSV invalide, ligne "
                                    + row.getRecordNumber()
                    );
                }

                String station = row.get("station");

                if (!AgentConfig.isKnownStation(station)) {
                    continue;
                }

                selectedRows++;

                LocalDateTime timestamp;

                try {

                    timestamp = LocalDateTime.parse(
                            row.get("timestamp"),
                            TIMESTAMP_FORMAT
                    );

                } catch (RuntimeException e) {

                    throw new IOException(
                            "Timestamp invalide, ligne "
                                    + row.getRecordNumber(),
                            e
                    );
                }

                if (timestamp.getMinute() != 0
                        || timestamp.getSecond() != 0) {

                    throw new IOException(
                            "Timestamp non horaire : " + timestamp
                    );
                }

                Set<String> seen = seenStations.computeIfAbsent(
                        timestamp,
                        key -> new HashSet<>()
                );

                if (!seen.add(station)) {

                    duplicateRows++;
                    rejectedTimestamps.add(timestamp);
                    continue;
                }

                if (!"1".equals(row.get("complete"))) {

                    invalidRows++;
                    rejectedTimestamps.add(timestamp);
                    continue;
                }

                try {

                    Measurement measurement = new Measurement(
                            Double.parseDouble(row.get("PM2.5")),
                            Double.parseDouble(row.get("PM10")),
                            Double.parseDouble(row.get("TEMP")),
                            Double.parseDouble(row.get("HUM"))
                    );

                    grouped.computeIfAbsent(
                            timestamp,
                            key -> new HashMap<>()
                    ).put(station, measurement);

                } catch (IllegalArgumentException e) {

                    invalidRows++;
                    rejectedTimestamps.add(timestamp);
                }
            }
        }

        // ==========================================
        // CONSTRUCTION DES FRAMES SYNCHRONISEES
        // ==========================================

        List<Frame> validFrames = new ArrayList<>();

        long excludedFrames = 0;

        for (LocalDateTime timestamp :
                new java.util.TreeSet<>(seenStations.keySet())) {

            Map<String, Measurement> measurements =
                    grouped.get(timestamp);

            if (rejectedTimestamps.contains(timestamp)
                    || measurements == null
                    || !measurements.keySet().containsAll(
                            AgentConfig.STATIONS)) {

                excludedFrames++;
                continue;
            }

            validFrames.add(
                    new Frame(timestamp, measurements)
            );
        }

        if (validFrames.isEmpty()) {

            throw new IOException(
                    "Aucun timestamp valide pour les stations : "
                            + AgentConfig.STATIONS
            );
        }

        LOGGER.info(
                "[Dataset] Lignes lues : " + totalRows
                        + " | Lignes selectionnees : " + selectedRows
                        + " | Lignes invalides : " + invalidRows
                        + " | Doublons : " + duplicateRows
                        + " | Timestamps exclus : " + excludedFrames
                        + " | Timestamps valides : " + validFrames.size()
        );

        LOGGER.info(
                "[Dataset] Premier timestamp : "
                        + validFrames.get(0).timestamp()
                        + " | Dernier timestamp : "
                        + validFrames.get(
                                validFrames.size() - 1
                        ).timestamp()
        );

        return new DatasetLoader(validFrames);
    }

    // ==========================================
    // ACCES AUX DONNEES
    // ==========================================

    public int size() {
        return frames.size();
    }

    public boolean hasCycle(long cycle) {
        return cycle >= 1 && cycle <= frames.size();
    }

    public Frame getFrame(long cycle) {

        if (!hasCycle(cycle)) {

            throw new IndexOutOfBoundsException(
                    "Cycle hors dataset : " + cycle
            );
        }

        return frames.get((int) (cycle - 1));
    }

    public LocalDateTime getTimestamp(long cycle) {
        return getFrame(cycle).timestamp();
    }

    public double[] getMeasurements(
            long cycle,
            String station
    ) {

        return getFrame(cycle)
                .getMeasurement(station)
                .toArray();
    }

    public List<Frame> getFrames() {
        return frames;
    }
}