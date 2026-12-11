package com.airquality.agents;

import jade.core.Agent;
import jade.core.behaviours.CyclicBehaviour;
import jade.lang.acl.ACLMessage;
import jade.lang.acl.MessageTemplate;

import java.io.IOException;
import java.util.LinkedHashMap;
import java.util.Map;
import java.util.logging.Level;
import java.util.logging.Logger;

public class PredictionAgent extends Agent {

    private static final long serialVersionUID = 1L;

    private static final Logger LOGGER =
            Logger.getLogger(PredictionAgent.class.getName());

    private PredictionClient predictionClient;
    private DatasetLoader dataset;
    private DashboardExporter dashboardExporter;

    private boolean apiReady = false;

    private long lastProcessedCycle = 0;

    private long processedCycles = 0;
    private long rejectedMessages = 0;
    private long duplicateMessages = 0;
    private long failedCycles = 0;

    @Override
    protected void setup() {

    	Object[] args = getArguments();

    	if (args == null
    	        || args.length != 1
    	        || !(args[0] instanceof DatasetLoader loader)) {

    	    LOGGER.severe("Dataset absent ou invalide.");
    	    doDelete();
    	    return;
    	}

    	dataset = loader;

    	try {

    	    dashboardExporter = new DashboardExporter();

    	    LOGGER.info(
    	            "[Dashboard] Export actif : "
    	                    + dashboardExporter.getOutputFile()
    	    );

    	} catch (IOException e) {

    	    LOGGER.log(
    	            Level.WARNING,
    	            "[Dashboard] Export indisponible.",
    	            e
    	    );
    	}

    	predictionClient = new PredictionClient();

        LOGGER.info(
                "Agent de prediction actif : " + getLocalName()
        );

        try {

            predictionClient.checkHealth();

            apiReady = true;

            LOGGER.info(
                    "[Prediction] API FastAPI disponible"
                            + " | Modele : gcn_skip"
                            + " | Configuration : " + AgentConfig.CONFIG
            );

        } catch (IOException e) {

            LOGGER.warning(
                    "[Prediction] API indisponible : "
                            + e.getMessage()
            );

        } catch (InterruptedException e) {

            Thread.currentThread().interrupt();
            doDelete();
            return;
        }

        startReceptionBehaviour();
    }

    // ==========================================
    // RECEPTION DES MESSAGES JADE
    // ==========================================

    private void startReceptionBehaviour() {

        MessageTemplate template = MessageTemplate.and(
                MessageTemplate.MatchPerformative(
                        ACLMessage.INFORM
                ),
                MessageTemplate.MatchOntology(
                        AgentConfig.ONTOLOGY_PREDICTION_REQUEST
                )
        );

        addBehaviour(new CyclicBehaviour(this) {

            @Override
            public void action() {

                ACLMessage message = receive(template);

                if (message == null) {
                    block();
                    return;
                }

                processPredictionRequest(message);
            }
        });
    }

    // ==========================================
    // VALIDATION DES REQUETES
    // ==========================================

    private void processPredictionRequest(ACLMessage message) {

        if (message.getSender() == null
                || message.getContent() == null) {

            rejectMessage("Message incomplet.");
            return;
        }

        String sender = message.getSender().getLocalName();

        if (!AgentConfig.COORDINATOR_NAME.equals(sender)) {

            rejectMessage(
                    "Expediteur non autorise : " + sender
            );

            return;
        }

        String[] parts = message.getContent().split(";", -1);

        if (parts.length != AgentConfig.EXPECTED_STATIONS + 1) {

            rejectMessage("Nombre de stations incorrect.");
            return;
        }

        long cycle;

        Map<String, double[]> measurements;

        try {

            cycle = Long.parseLong(parts[0]);

            if (cycle <= 0) {

                rejectMessage("Numero de cycle invalide.");
                return;
            }

            if (!("cycle-" + cycle).equals(
                    message.getConversationId())) {

                rejectMessage("Conversation ID invalide.");
                return;
            }

            if (cycle <= lastProcessedCycle) {

                duplicateMessages++;
                return;
            }

            measurements = parseMeasurements(parts);

            if (measurements == null) {
                return;
            }

        } catch (NumberFormatException e) {

            rejectMessage("Donnees numeriques invalides.");
            return;
        }

        LOGGER.info(
                "[Prediction] Cycle " + cycle
                        + " valide | Stations : "
                        + measurements.size()
                        + "/" + AgentConfig.EXPECTED_STATIONS
        );

        try {

            processMeasurements(cycle, measurements);

            lastProcessedCycle = cycle;
            processedCycles++;

        } catch (IOException e) {

            failedCycles++;
            apiReady = false;

            LOGGER.warning(
                    "[Prediction] Echec du cycle " + cycle
                            + " | " + e.getMessage()
            );

        } catch (InterruptedException e) {

            failedCycles++;

            Thread.currentThread().interrupt();
            doDelete();

        } catch (RuntimeException e) {

            failedCycles++;

            LOGGER.log(
                    Level.SEVERE,
                    "[Prediction] Erreur cycle " + cycle,
                    e
            );
        }
    }

    // ==========================================
    // EXTRACTION DES MESURES
    // ==========================================

    private Map<String, double[]> parseMeasurements(
            String[] parts
    ) {

        Map<String, double[]> measurements =
                new LinkedHashMap<>();

        for (int i = 1; i < parts.length; i++) {

            String[] values = parts[i].split(",", -1);

            if (values.length != AgentConfig.FEATURE_COUNT + 1) {

                rejectMessage("Format des mesures invalide.");
                return null;
            }

            String station = values[0];

            if (!AgentConfig.isKnownStation(station)
                    || measurements.containsKey(station)) {

                rejectMessage(
                        "Station inconnue ou dupliquee : "
                                + station
                );

                return null;
            }

            double[] data =
                    new double[AgentConfig.FEATURE_COUNT];

            for (int j = 0; j < data.length; j++) {

                data[j] = Double.parseDouble(values[j + 1]);
            }

            if (!AgentConfig.isValidMeasurement(data)) {

                rejectMessage(
                        "Mesures invalides : " + station
                );

                return null;
            }

            try {

                new DatasetLoader.Measurement(
                        data[AgentConfig.PM25_INDEX],
                        data[AgentConfig.PM10_INDEX],
                        data[AgentConfig.TEMPERATURE_INDEX],
                        data[AgentConfig.HUMIDITY_INDEX]
                );

            } catch (IllegalArgumentException e) {

                rejectMessage(
                        "Mesures incompatibles avec FastAPI : "
                                + station
                );

                return null;
            }

            measurements.put(station, data);
        }

        if (!measurements.keySet().containsAll(
                AgentConfig.STATIONS)) {

            rejectMessage("Stations manquantes.");
            return null;
        }

        Map<String, double[]> orderedMeasurements =
                new LinkedHashMap<>();

        for (String station : AgentConfig.STATIONS) {

            orderedMeasurements.put(
                    station,
                    measurements.get(station)
            );
        }

        return orderedMeasurements;
    }

    // ==========================================
    // APPEL DU MODELE GNN
    // ==========================================

    private void processMeasurements(
            long cycle,
            Map<String, double[]> measurements
    ) throws IOException, InterruptedException {

        if (!apiReady) {

            predictionClient.checkHealth();

            apiReady = true;

            LOGGER.info(
                    "[Prediction] Connexion API retablie."
            );
        }

        LOGGER.info(
                "[Prediction] Cycle " + cycle
                        + " | Envoi des mesures au GNN..."
        );

        long startTime = System.nanoTime();

        PredictionClient.PredictionResult result =
                predictionClient.predict(
                        cycle,
                        measurements
                );

        double latencyMs =
                (System.nanoTime() - startTime) / 1_000_000.0;
        if (dashboardExporter != null) {

            try {

                dashboardExporter.export(
                        dataset.getTimestamp(cycle),
                        measurements,
                        result,
                        latencyMs
                );

            } catch (IOException | RuntimeException e) {

                LOGGER.log(
                        Level.WARNING,
                        "[Dashboard] Echec export cycle " + cycle,
                        e
                );
            }
        }

        LOGGER.info(
                "[Prediction] Cycle " + result.cycle()
                        + " | Modele : " + result.model()
                        + " | Horizon : "
                        + result.horizonHours() + " heure"
        );

        for (String station : AgentConfig.STATIONS) {

            double currentPm25 = measurements.get(station)
                    [AgentConfig.PM25_INDEX];

            double predictedPm25 =
                    result.predictions().get(station);

            LOGGER.info(String.format(
                    "[GNN] Cycle %d | Station : %s"
                            + " | PM2.5 actuel : %.2f"
                            + " | PM2.5 predit (t+1h) : %.2f"
                            + " %s",
                    cycle,
                    station,
                    currentPm25,
                    predictedPm25,
                    result.unit()
            ));
        }

        LOGGER.info(String.format(
                "[Prediction] Cycle %d termine"
                        + " | Predictions : %d"
                        + " | Latence HTTP : %.2f ms",
                cycle,
                result.predictions().size(),
                latencyMs
        ));
    }

    // ==========================================
    // GESTION DES ERREURS
    // ==========================================

    private void rejectMessage(String reason) {

        rejectedMessages++;

        LOGGER.warning(
                "[Prediction] Message rejete : " + reason
        );
    }

    // ==========================================
    // STATISTIQUES FINALES
    // ==========================================

    @Override
    protected void takeDown() {

        LOGGER.info(
                "[Prediction] Statistiques finales"
                        + " | Cycles predits : " + processedCycles
                        + " | Messages rejetes : " + rejectedMessages
                        + " | Doublons : " + duplicateMessages
                        + " | Echecs : " + failedCycles
        );

        LOGGER.info("Agent de prediction arrete.");
    }
}