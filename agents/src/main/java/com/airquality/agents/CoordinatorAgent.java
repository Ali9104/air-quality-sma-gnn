
package com.airquality.agents;

import jade.core.Agent;
import jade.core.AID;
import jade.core.behaviours.CyclicBehaviour;
import jade.core.behaviours.TickerBehaviour;
import jade.lang.acl.ACLMessage;
import jade.lang.acl.MessageTemplate;

import java.util.HashMap;
import java.util.Iterator;
import java.util.Map;
import java.util.StringJoiner;
import java.util.concurrent.TimeUnit;
import java.util.logging.Logger;

public class CoordinatorAgent extends Agent {

    private static final long serialVersionUID = 1L;

    private static final Logger LOGGER =
            Logger.getLogger(CoordinatorAgent.class.getName());

    private final Map<Long, CycleData> pendingCycles =
            new HashMap<>();

    private long lastClosedCycle = 0;

    // Statistiques de fonctionnement
    private long completedCycles = 0;
    private long expiredCycles = 0;
    private long rejectedMessages = 0;
    private long duplicateMessages = 0;
    private long supersededCycles = 0;

    private static final class CycleData {

        private final long createdAt = System.nanoTime();

        private final Map<String, double[]> measurements =
                new HashMap<>();
    }

    @Override
    protected void setup() {

        LOGGER.info(
                "Coordinateur actif : " + getLocalName()
                + " | Stations attendues : "
                + AgentConfig.EXPECTED_STATIONS
        );

        startReceptionBehaviour();
        startCleanupBehaviour();
    }

    // ==========================================
    // RECEPTION DES MESURES
    // ==========================================

    private void startReceptionBehaviour() {

        MessageTemplate template = MessageTemplate.and(

                MessageTemplate.MatchPerformative(
                        ACLMessage.INFORM
                ),

                MessageTemplate.MatchOntology(
                        AgentConfig.ONTOLOGY_STATION_MEASUREMENT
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

                processStationMessage(message);
            }
        });
    }

    private void processStationMessage(ACLMessage message) {

        if (message.getSender() == null
                || message.getContent() == null) {

            rejectMessage("Message incomplet.");
            return;
        }

        String station =
                message.getSender().getLocalName();

        if (!AgentConfig.isKnownStation(station)) {

            rejectMessage(
                    "Station inconnue : " + station
            );

            return;
        }

        String[] values =
                message.getContent().split(",", -1);

        if (values.length != AgentConfig.FEATURE_COUNT + 1) {

            rejectMessage(
                    "Format invalide : " + station
            );

            return;
        }

        try {

            long cycle = Long.parseLong(values[0]);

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

            if (cycle <= lastClosedCycle) {

                rejectedMessages++;
                return;
            }

            double[] data =
                    new double[AgentConfig.FEATURE_COUNT];

            for (int i = 0; i < data.length; i++) {

                data[i] = Double.parseDouble(values[i + 1]);
            }

            if (!AgentConfig.isValidMeasurement(data)) {

                rejectMessage(
                        "Mesures invalides : " + station
                );

                return;
            }

            CycleData cycleData =
                    pendingCycles.computeIfAbsent(
                            cycle,
                            key -> new CycleData()
                    );

            if (cycleData.measurements.putIfAbsent(
                    station, data
            ) != null) {

                duplicateMessages++;

                LOGGER.fine(
                        "Doublon ignore : "
                        + station + " | Cycle " + cycle
                );

                return;
            }

            LOGGER.info(
                    "[Coordinateur] Cycle " + cycle
                    + " | Station : " + station
                    + " (" + cycleData.measurements.size()
                    + "/" + AgentConfig.EXPECTED_STATIONS
                    + ")"
            );

            if (cycleData.measurements.keySet().containsAll(
                    AgentConfig.STATIONS)) {

                processCompletedCycle(cycle, cycleData);
            }

        } catch (NumberFormatException e) {

            rejectMessage(
                    "Donnees numeriques invalides : " + station
            );
        }
    }

    private void rejectMessage(String reason) {

        rejectedMessages++;

        LOGGER.warning(
                "[Coordinateur] Message rejete : " + reason
        );
    }

    // ==========================================
    // TRAITEMENT DES CYCLES COMPLETS
    // ==========================================

    private void processCompletedCycle(
            long cycle,
            CycleData cycleData
    ) {

        double totalPm25 = 0;

        for (double[] data : cycleData.measurements.values()) {

            totalPm25 += data[AgentConfig.PM25_INDEX];
        }

        double averagePm25 =
                totalPm25 / cycleData.measurements.size();

        completedCycles++;

        LOGGER.info(String.format(
                "[Coordinateur] Cycle %d complet"
                + " | PM2.5 moyen : %.2f"
                + " | Stations : %d/%d",
                cycle,
                averagePm25,
                cycleData.measurements.size(),
                AgentConfig.EXPECTED_STATIONS
        ));

        sendToPrediction(
                cycle,
                cycleData.measurements
        );

        pendingCycles.remove(cycle);

        closeCycle(cycle);
    }

    // ==========================================
    // TRANSMISSION AU PREDICTION AGENT
    // ==========================================

    private void sendToPrediction(
            long cycle,
            Map<String, double[]> measurements
    ) {

        StringJoiner content = new StringJoiner(";");

        content.add(String.valueOf(cycle));

        // Ordre stable des stations et des caracteristiques
        for (String station : AgentConfig.STATIONS) {

            double[] data = measurements.get(station);

            StringJoiner stationData =
                    new StringJoiner(",");

            stationData.add(station);

            for (double value : data) {

                stationData.add(String.valueOf(value));
            }

            content.add(stationData.toString());
        }

        ACLMessage message =
                new ACLMessage(ACLMessage.INFORM);

        message.addReceiver(new AID(
                AgentConfig.PREDICTION_NAME,
                AID.ISLOCALNAME
        ));

        message.setOntology(
                AgentConfig.ONTOLOGY_PREDICTION_REQUEST
        );

        message.setConversationId(
                "cycle-" + cycle
        );

        message.setContent(content.toString());

        send(message);

        LOGGER.info(
                "[Coordinateur] Cycle " + cycle
                + " transmis au PredictionAgent"
        );
    }

    // ==========================================
    // GESTION DES CYCLES FERMES
    // ==========================================

    private void closeCycle(long cycle) {

        lastClosedCycle =
                Math.max(lastClosedCycle, cycle);

        Iterator<Map.Entry<Long, CycleData>> iterator =
                pendingCycles.entrySet().iterator();

        while (iterator.hasNext()) {

            Map.Entry<Long, CycleData> entry =
                    iterator.next();

            if (entry.getKey() <= lastClosedCycle) {

                supersededCycles++;

                LOGGER.warning(
                        "[Coordinateur] Cycle "
                        + entry.getKey()
                        + " abandonne au profit d'un cycle recent."
                );

                iterator.remove();
            }
        }
    }

    // ==========================================
    // NETTOYAGE DES CYCLES EXPIRES
    // ==========================================

    private void startCleanupBehaviour() {

        addBehaviour(new TickerBehaviour(
                this,
                AgentConfig.CLEANUP_INTERVAL_MS
        ) {

            @Override
            protected void onTick() {

                cleanupExpiredCycles();
            }
        });
    }

    private void cleanupExpiredCycles() {

        long now = System.nanoTime();

        long timeout = TimeUnit.MILLISECONDS.toNanos(
                AgentConfig.CYCLE_TIMEOUT_MS
        );

        long highestExpiredCycle = lastClosedCycle;

        Iterator<Map.Entry<Long, CycleData>> iterator =
                pendingCycles.entrySet().iterator();

        while (iterator.hasNext()) {

            Map.Entry<Long, CycleData> entry =
                    iterator.next();

            CycleData data = entry.getValue();

            if (now - data.createdAt >= timeout) {

                expiredCycles++;

                LOGGER.warning(
                        "[Coordinateur] Cycle "
                        + entry.getKey()
                        + " expire | Stations recues : "
                        + data.measurements.size()
                        + "/" + AgentConfig.EXPECTED_STATIONS
                );

                for (String station : AgentConfig.STATIONS) {

                    if (!data.measurements.containsKey(station)) {

                        LOGGER.warning(
                                "Station manquante : " + station
                        );
                    }
                }

                highestExpiredCycle = Math.max(
                        highestExpiredCycle,
                        entry.getKey()
                );

                iterator.remove();
            }
        }

        closeCycle(highestExpiredCycle);
    }

    // ==========================================
    // ARRET ET STATISTIQUES
    // ==========================================

    @Override
    protected void takeDown() {

        LOGGER.info(
                "[Coordinateur] Statistiques finales"
                + " | Cycles complets : " + completedCycles
                + " | Cycles expires : " + expiredCycles
                + " | Cycles abandonnes : " + supersededCycles
                + " | Messages rejetes : " + rejectedMessages
                + " | Doublons : " + duplicateMessages
                + " | Cycles encore en attente : "
                + pendingCycles.size()
        );

        pendingCycles.clear();

        LOGGER.info("Coordinateur arrete.");
    }
}
