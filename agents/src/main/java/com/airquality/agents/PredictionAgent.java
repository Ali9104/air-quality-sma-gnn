
package com.airquality.agents;

import jade.core.Agent;
import jade.core.behaviours.CyclicBehaviour;
import jade.lang.acl.ACLMessage;
import jade.lang.acl.MessageTemplate;

import java.util.LinkedHashMap;
import java.util.Map;
import java.util.logging.Level;
import java.util.logging.Logger;

public class PredictionAgent extends Agent {

    private static final long serialVersionUID = 1L;

    private static final Logger LOGGER =
            Logger.getLogger(PredictionAgent.class.getName());

    private long lastProcessedCycle = 0;

    // Statistiques
    private long processedCycles = 0;
    private long rejectedMessages = 0;
    private long duplicateMessages = 0;
    private long failedCycles = 0;

    @Override
    protected void setup() {

        LOGGER.info(
                "Agent de prediction actif : " + getLocalName()
        );

        startReceptionBehaviour();
    }

    // ==========================================
    // RECEPTION DES MESSAGES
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

    private void processPredictionRequest(
            ACLMessage message
    ) {

        if (message.getSender() == null
                || message.getContent() == null) {

            rejectMessage("Message incomplet.");
            return;
        }

        String sender =
                message.getSender().getLocalName();

        if (!AgentConfig.COORDINATOR_NAME.equals(sender)) {

            rejectMessage(
                    "Expediteur non autorise : " + sender
            );

            return;
        }

        String[] parts =
                message.getContent().split(";", -1);

        if (parts.length != AgentConfig.EXPECTED_STATIONS + 1) {

            rejectMessage(
                    "Nombre de stations incorrect."
            );

            return;
        }

        try {

            long cycle = Long.parseLong(parts[0]);

            if (cycle <= 0) {

                rejectMessage("Numero de cycle invalide.");
                return;
            }

            if (!("cycle-" + cycle).equals(
                    message.getConversationId())) {

                rejectMessage(
                        "Identifiant de conversation invalide."
                );

                return;
            }

            if (cycle <= lastProcessedCycle) {

                duplicateMessages++;

                LOGGER.fine(
                        "Cycle ancien ou deja traite : " + cycle
                );

                return;
            }

            Map<String, double[]> measurements =
                    parseMeasurements(parts);

            if (measurements == null) {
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

            } catch (RuntimeException e) {

                failedCycles++;

                LOGGER.log(
                        Level.SEVERE,
                        "Erreur de traitement du cycle " + cycle,
                        e
                );
            }

        } catch (NumberFormatException e) {

            rejectMessage(
                    "Donnees numeriques invalides."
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

            String[] values =
                    parts[i].split(",", -1);

            if (values.length != AgentConfig.FEATURE_COUNT + 1) {

                rejectMessage(
                        "Format des mesures invalide."
                );

                return null;
            }

            String station = values[0];

            if (!AgentConfig.isKnownStation(station)) {

                rejectMessage(
                        "Station inconnue : " + station
                );

                return null;
            }

            if (measurements.containsKey(station)) {

                rejectMessage(
                        "Station presente plusieurs fois : "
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

            measurements.put(station, data);
        }

        if (!measurements.keySet().containsAll(
                AgentConfig.STATIONS)) {

            rejectMessage(
                    "Une ou plusieurs stations sont manquantes."
            );

            return null;
        }

        // Garantir un ordre stable pour le futur GNN.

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
    // TRAITEMENT DES DONNEES
    // ==========================================

    private void processMeasurements(
            long cycle,
            Map<String, double[]> measurements
    ) {

        double[][] features =
                buildFeatureMatrix(measurements);

        LOGGER.info(
                "[Prediction] Cycle " + cycle
                + " | Matrice preparee : "
                + features.length + " x "
                + AgentConfig.FEATURE_COUNT
        );

        for (int i = 0; i < features.length; i++) {

            LOGGER.info(String.format(
                    "[Prediction] %s"
                    + " | PM2.5 : %.2f"
                    + " | PM10 : %.2f"
                    + " | TEMP : %.2f"
                    + " | HUM : %.2f",
                    AgentConfig.STATIONS.get(i),
                    features[i][AgentConfig.PM25_INDEX],
                    features[i][AgentConfig.PM10_INDEX],
                    features[i][AgentConfig.TEMPERATURE_INDEX],
                    features[i][AgentConfig.HUMIDITY_INDEX]
            ));
        }

        // Point d'integration de la future API FastAPI.
        // Aucun resultat GNN fictif n'est genere.

        LOGGER.info(
                "[Prediction] Cycle " + cycle
                + " | Donnees pretes pour integration GNN."
        );
    }

    private double[][] buildFeatureMatrix(
            Map<String, double[]> measurements
    ) {

        double[][] features = new double[
                AgentConfig.EXPECTED_STATIONS
        ][
                AgentConfig.FEATURE_COUNT
        ];

        for (int i = 0; i < AgentConfig.STATIONS.size(); i++) {

            String station = AgentConfig.STATIONS.get(i);

            double[] data = measurements.get(station);

            System.arraycopy(
                    data,
                    0,
                    features[i],
                    0,
                    AgentConfig.FEATURE_COUNT
            );
        }

        return features;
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
    // ARRET ET STATISTIQUES
    // ==========================================

    @Override
    protected void takeDown() {

        LOGGER.info(
                "[Prediction] Statistiques finales"
                + " | Cycles prepares : " + processedCycles
                + " | Messages rejetes : " + rejectedMessages
                + " | Cycles anciens ou doublons : "
                + duplicateMessages
                + " | Echecs : " + failedCycles
        );

        LOGGER.info("Agent de prediction arrete.");
    }
}
