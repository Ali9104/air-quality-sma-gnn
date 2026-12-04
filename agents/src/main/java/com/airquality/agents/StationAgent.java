
package com.airquality.agents;

import jade.core.Agent;
import jade.core.AID;
import jade.core.behaviours.TickerBehaviour;
import jade.core.behaviours.CyclicBehaviour;
import jade.lang.acl.ACLMessage;
import jade.lang.acl.MessageTemplate;

import java.util.HashMap;
import java.util.Iterator;
import java.util.List;
import java.util.Map;
import java.util.Random;
import java.util.concurrent.TimeUnit;
import java.util.logging.Logger;

public class StationAgent extends Agent {

    private static final long serialVersionUID = 1L;

    private static final Logger LOGGER =
            Logger.getLogger(StationAgent.class.getName());

    private String stationName;
    private long cycle = 0;

    private final Random random = new Random();

    private List<String> neighbors;

    private final Map<Long, CycleData> pendingCycles =
            new HashMap<>();

    private long lastClosedCycle = 0;

    // Donnees associees a un cycle
    private static final class CycleData {

        private final long createdAt = System.nanoTime();

        private Double localPm25;

        private final Map<String, Double> neighborMeasurements =
                new HashMap<>();
    }

    @Override
    protected void setup() {

        stationName = getLocalName();

        if (!AgentConfig.isKnownStation(stationName)) {

            LOGGER.severe(
                    "Station inconnue : " + stationName
            );

            doDelete();
            return;
        }

        neighbors = AgentConfig.getNeighbors(stationName);

        LOGGER.info(
                "Station active : " + stationName
                + " | Voisins : " + neighbors
        );

        startMeasurementBehaviour();
        startReceptionBehaviour();
        startCleanupBehaviour();
    }

    // ==========================================
    // GENERATION ET TRANSMISSION DES MESURES
    // ==========================================

    private void startMeasurementBehaviour() {

        addBehaviour(new TickerBehaviour(
                this,
                AgentConfig.MEASUREMENT_INTERVAL_MS
        ) {

            @Override
            protected void onTick() {

                cycle++;

                double[] data = generateMeasurements();

                if (!AgentConfig.isValidMeasurement(data)) {

                    LOGGER.warning(
                            stationName + " : mesures invalides."
                    );

                    return;
                }

                double pm25 = data[AgentConfig.PM25_INDEX];

                if (cycle > lastClosedCycle) {

                    CycleData cycleData =
                            pendingCycles.computeIfAbsent(
                                    cycle,
                                    key -> new CycleData()
                            );

                    cycleData.localPm25 = pm25;
                }

                LOGGER.info(String.format(
                        "[%s] Cycle %d | PM2.5: %.2f"
                        + " | PM10: %.2f"
                        + " | TEMP: %.2f"
                        + " | HUM: %.2f",
                        stationName,
                        cycle,
                        data[AgentConfig.PM25_INDEX],
                        data[AgentConfig.PM10_INDEX],
                        data[AgentConfig.TEMPERATURE_INDEX],
                        data[AgentConfig.HUMIDITY_INDEX]
                ));

                sendToCoordinator(cycle, data);

                sendToNeighbors(cycle, pm25);

                computeCollaborativeAverage(cycle);
            }
        });
    }

    // Source de donnees temporaire.
    // A remplacer par le dataset reel.

    private double[] generateMeasurements() {

        double pm25 = 10 + random.nextDouble() * 140;

        double pm10 = pm25 + random.nextDouble() * 60;

        double temperature = 5 + random.nextDouble() * 30;

        double humidity = 20 + random.nextDouble() * 70;

        double[] data = new double[AgentConfig.FEATURE_COUNT];

        data[AgentConfig.PM25_INDEX] = pm25;
        data[AgentConfig.PM10_INDEX] = pm10;
        data[AgentConfig.TEMPERATURE_INDEX] = temperature;
        data[AgentConfig.HUMIDITY_INDEX] = humidity;

        return data;
    }

    private void sendToCoordinator(
            long currentCycle,
            double[] data
    ) {

        ACLMessage message =
                new ACLMessage(ACLMessage.INFORM);

        message.addReceiver(new AID(
                AgentConfig.COORDINATOR_NAME,
                AID.ISLOCALNAME
        ));

        message.setOntology(
                AgentConfig.ONTOLOGY_STATION_MEASUREMENT
        );

        message.setConversationId(
                "cycle-" + currentCycle
        );

        StringBuilder content =
                new StringBuilder(
                        String.valueOf(currentCycle)
                );

        for (double value : data) {
            content.append(",").append(value);
        }

        message.setContent(content.toString());

        send(message);
    }

    private void sendToNeighbors(
            long currentCycle,
            double pm25
    ) {

        if (neighbors.isEmpty()) {
            return;
        }

        ACLMessage message =
                new ACLMessage(ACLMessage.INFORM);

        for (String neighbor : neighbors) {

            message.addReceiver(
                    new AID(neighbor, AID.ISLOCALNAME)
            );
        }

        message.setOntology(
                AgentConfig.ONTOLOGY_NEIGHBOR_MEASUREMENT
        );

        message.setConversationId(
                "cycle-" + currentCycle
        );

        message.setContent(
                currentCycle + "," + pm25
        );

        send(message);
    }

    // ==========================================
    // RECEPTION DES MESURES DES VOISINS
    // ==========================================

    private void startReceptionBehaviour() {

        MessageTemplate template = MessageTemplate.and(

                MessageTemplate.MatchPerformative(
                        ACLMessage.INFORM
                ),

                MessageTemplate.MatchOntology(
                        AgentConfig.ONTOLOGY_NEIGHBOR_MEASUREMENT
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

                processNeighborMessage(message);
            }
        });
    }

    private void processNeighborMessage(
            ACLMessage message
    ) {

        if (message.getSender() == null
                || message.getContent() == null) {

            LOGGER.warning("Message incomplet ignore.");
            return;
        }

        String sender =
                message.getSender().getLocalName();

        if (!AgentConfig.isNeighbor(stationName, sender)) {

            LOGGER.warning(
                    stationName
                    + " : expediteur non autorise : "
                    + sender
            );

            return;
        }

        String[] values =
                message.getContent().split(",", -1);

        if (values.length != 2) {

            LOGGER.warning(
                    "Format de message voisin invalide."
            );

            return;
        }

        try {

            long receivedCycle =
                    Long.parseLong(values[0]);

            double neighborPm25 =
                    Double.parseDouble(values[1]);

            if (receivedCycle <= 0
                    || !AgentConfig.isValidPm25(neighborPm25)) {

                LOGGER.warning(
                        "Mesure voisine invalide : " + sender
                );

                return;
            }

            if (!("cycle-" + receivedCycle).equals(
                    message.getConversationId())) {

                LOGGER.warning(
                        "Identifiant de conversation invalide."
                );

                return;
            }

            // Ignorer les cycles deja fermes.

            if (receivedCycle <= lastClosedCycle) {
                return;
            }

            // Limiter les messages trop en avance.

            if (receivedCycle > cycle + 1) {

                LOGGER.warning(
                        "Cycle trop en avance : "
                        + receivedCycle
                );

                return;
            }

            CycleData cycleData =
                    pendingCycles.computeIfAbsent(
                            receivedCycle,
                            key -> new CycleData()
                    );

            // Ignorer les doublons.

            if (cycleData.neighborMeasurements.putIfAbsent(
                    sender, neighborPm25
            ) != null) {

                return;
            }

            LOGGER.info(String.format(
                    "[%s] Voisin : %s | Cycle : %d"
                    + " | PM2.5 : %.2f",
                    stationName,
                    sender,
                    receivedCycle,
                    neighborPm25
            ));

            computeCollaborativeAverage(receivedCycle);

        } catch (NumberFormatException e) {

            LOGGER.warning(
                    "Message numerique invalide : " + sender
            );
        }
    }

    // ==========================================
    // CALCUL COLLABORATIF
    // ==========================================

    private void computeCollaborativeAverage(
            long currentCycle
    ) {

        CycleData cycleData =
                pendingCycles.get(currentCycle);

        if (cycleData == null
                || cycleData.localPm25 == null) {

            return;
        }

        double total = cycleData.localPm25;

        for (String neighbor : neighbors) {

            Double neighborPm25 =
                    cycleData.neighborMeasurements.get(neighbor);

            if (neighborPm25 == null) {
                return;
            }

            total += neighborPm25;
        }

        double average =
                total / (neighbors.size() + 1);

        LOGGER.info(String.format(
                "[%s] Cycle %d | PM2.5 local : %.2f"
                + " | Moyenne collaborative : %.2f",
                stationName,
                currentCycle,
                cycleData.localPm25,
                average
        ));

        closeCycle(currentCycle);
    }

    private void closeCycle(long closedCycle) {

        lastClosedCycle =
                Math.max(lastClosedCycle, closedCycle);

        pendingCycles.keySet().removeIf(
                id -> id <= lastClosedCycle
        );
    }

    // ==========================================
    // NETTOYAGE DES CYCLES INCOMPLETS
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

                LOGGER.warning(
                        "[" + stationName + "] Cycle "
                        + entry.getKey()
                        + " expire | Voisins recus : "
                        + data.neighborMeasurements.size()
                        + "/" + neighbors.size()
                );

                highestExpiredCycle = Math.max(
                        highestExpiredCycle,
                        entry.getKey()
                );

                iterator.remove();
            }
        }

        closeCycle(highestExpiredCycle);
    }

    @Override
    protected void takeDown() {

        pendingCycles.clear();

        LOGGER.info(
                "Station arretee : " + stationName
        );
    }
}
