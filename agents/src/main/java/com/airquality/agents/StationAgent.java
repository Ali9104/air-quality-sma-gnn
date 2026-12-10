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
import java.util.concurrent.TimeUnit;
import java.util.logging.Logger;

public class StationAgent extends Agent {

    private static final long serialVersionUID = 1L;

    private static final Logger LOGGER =
            Logger.getLogger(StationAgent.class.getName());

    private String stationName;
    private DatasetLoader dataset;
    private List<String> neighbors;

    private long cycle = 0;
    private long lastClosedCycle = 0;

    private boolean replayFinished = false;

    private final Map<Long, CycleData> pendingCycles =
            new HashMap<>();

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
            LOGGER.severe("Station inconnue : " + stationName);
            doDelete();
            return;
        }

        Object[] args = getArguments();

        if (args == null
                || args.length != 1
                || !(args[0] instanceof DatasetLoader loader)) {

            LOGGER.severe(
                    stationName + " : dataset absent ou invalide."
            );

            doDelete();
            return;
        }

        dataset = loader;
        neighbors = AgentConfig.getNeighbors(stationName);

        LOGGER.info(
                "Station active : " + stationName
                        + " | Voisins : " + neighbors
                        + " | Cycles disponibles : " + dataset.size()
        );

        startReplayBehaviour();
        startReceptionBehaviour();
        startCleanupBehaviour();
    }

    // ==========================================
    // RECEPTION DES SIGNAUX DE L'HORLOGE
    // ==========================================

    private void startReplayBehaviour() {

        MessageTemplate template = MessageTemplate.and(
                MessageTemplate.MatchPerformative(ACLMessage.INFORM),
                MessageTemplate.or(
                        MessageTemplate.MatchOntology(
                                ReplayClockAgent.ONTOLOGY_REPLAY_TICK
                        ),
                        MessageTemplate.MatchOntology(
                                ReplayClockAgent.ONTOLOGY_REPLAY_END
                        )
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

                if (message.getSender() == null
                        || !ReplayClockAgent.AGENT_NAME.equals(
                                message.getSender().getLocalName())) {

                    LOGGER.warning(
                            stationName + " : horloge non autorisee."
                    );

                    return;
                }

                if (ReplayClockAgent.ONTOLOGY_REPLAY_END.equals(
                        message.getOntology())) {

                    processReplayEnd(message);
                    return;
                }

                processReplayTick(message);
            }
        });
    }

    private void processReplayTick(ACLMessage message) {

        if (replayFinished || message.getContent() == null) {
            return;
        }

        String[] parts = message.getContent().split(",", -1);

        if (parts.length != 2) {
            LOGGER.warning("Signal temporel invalide.");
            return;
        }

        try {

            long receivedCycle = Long.parseLong(parts[0]);

            if (!dataset.hasCycle(receivedCycle)
                    || receivedCycle <= cycle
                    || receivedCycle <= lastClosedCycle) {
                return;
            }

            if (!("cycle-" + receivedCycle).equals(
                    message.getConversationId())) {
                return;
            }

            DatasetLoader.Frame frame =
                    dataset.getFrame(receivedCycle);

            if (!frame.timestamp().toString().equals(parts[1])) {

                LOGGER.warning(
                        stationName + " : timestamp incoherent."
                );

                return;
            }

            double[] data =
                    dataset.getMeasurements(receivedCycle, stationName);

            if (!AgentConfig.isValidMeasurement(data)) {

                LOGGER.warning(
                        stationName + " : mesures invalides."
                );

                return;
            }

            if (receivedCycle > cycle + 1) {

                LOGGER.warning(
                        stationName + " : cycles manquants entre "
                                + cycle + " et " + receivedCycle
                );
            }

            cycle = receivedCycle;

            double pm25 = data[AgentConfig.PM25_INDEX];

            CycleData cycleData = pendingCycles.computeIfAbsent(
                    cycle,
                    key -> new CycleData()
            );

            cycleData.localPm25 = pm25;

            LOGGER.info(String.format(
                    "[%s] Cycle %d | Timestamp : %s"
                            + " | PM2.5 : %.2f"
                            + " | PM10 : %.2f"
                            + " | TEMP : %.2f"
                            + " | HUM : %.2f",
                    stationName,
                    cycle,
                    frame.timestamp(),
                    data[AgentConfig.PM25_INDEX],
                    data[AgentConfig.PM10_INDEX],
                    data[AgentConfig.TEMPERATURE_INDEX],
                    data[AgentConfig.HUMIDITY_INDEX]
            ));

            sendToCoordinator(cycle, data);
            sendToNeighbors(cycle, pm25);
            computeCollaborativeAverage(cycle);

        } catch (NumberFormatException e) {

            LOGGER.warning(
                    stationName + " : numero de cycle invalide."
            );
        }
    }

    private void processReplayEnd(ACLMessage message) {

        if (!"replay-end".equals(message.getConversationId())
                || message.getContent() == null) {
            return;
        }

        try {

            long finalCycle = Long.parseLong(message.getContent());

            if (finalCycle != dataset.size()) {
                return;
            }

            replayFinished = true;

            LOGGER.info(
                    "[" + stationName + "] Fin du rejeu"
                            + " | Dernier cycle traite : " + cycle
            );

        } catch (NumberFormatException e) {
            LOGGER.warning("Signal de fin invalide.");
        }
    }

    // ==========================================
    // TRANSMISSION AU COORDINATEUR
    // ==========================================

    private void sendToCoordinator(
            long currentCycle,
            double[] data
    ) {

        ACLMessage message = new ACLMessage(ACLMessage.INFORM);

        message.addReceiver(new AID(
                AgentConfig.COORDINATOR_NAME,
                AID.ISLOCALNAME
        ));

        message.setOntology(
                AgentConfig.ONTOLOGY_STATION_MEASUREMENT
        );

        message.setConversationId("cycle-" + currentCycle);

        StringBuilder content =
                new StringBuilder(String.valueOf(currentCycle));

        for (double value : data) {
            content.append(",").append(value);
        }

        message.setContent(content.toString());

        send(message);
    }

    // ==========================================
    // COMMUNICATION ENTRE STATIONS
    // ==========================================

    private void sendToNeighbors(
            long currentCycle,
            double pm25
    ) {

        if (neighbors.isEmpty()) {
            return;
        }

        ACLMessage message = new ACLMessage(ACLMessage.INFORM);

        for (String neighbor : neighbors) {

            message.addReceiver(
                    new AID(neighbor, AID.ISLOCALNAME)
            );
        }

        message.setOntology(
                AgentConfig.ONTOLOGY_NEIGHBOR_MEASUREMENT
        );

        message.setConversationId("cycle-" + currentCycle);

        message.setContent(currentCycle + "," + pm25);

        send(message);
    }

    private void startReceptionBehaviour() {

        MessageTemplate template = MessageTemplate.and(
                MessageTemplate.MatchPerformative(ACLMessage.INFORM),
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

    private void processNeighborMessage(ACLMessage message) {

        if (message.getSender() == null
                || message.getContent() == null) {
            return;
        }

        String sender = message.getSender().getLocalName();

        if (!AgentConfig.isNeighbor(stationName, sender)) {

            LOGGER.warning(
                    stationName + " : voisin non autorise : " + sender
            );

            return;
        }

        String[] values = message.getContent().split(",", -1);

        if (values.length != 2) {
            LOGGER.warning("Format de message voisin invalide.");
            return;
        }

        try {

            long receivedCycle = Long.parseLong(values[0]);
            double neighborPm25 = Double.parseDouble(values[1]);

            if (!dataset.hasCycle(receivedCycle)
                    || !AgentConfig.isValidPm25(neighborPm25)
                    || neighborPm25 > 1000) {
                return;
            }

            if (!("cycle-" + receivedCycle).equals(
                    message.getConversationId())) {
                return;
            }

            if (receivedCycle <= lastClosedCycle
                    || receivedCycle > cycle + 1) {
                return;
            }

            if (replayFinished && receivedCycle > cycle) {
                return;
            }

            CycleData cycleData = pendingCycles.computeIfAbsent(
                    receivedCycle,
                    key -> new CycleData()
            );

            if (cycleData.neighborMeasurements.putIfAbsent(
                    sender, neighborPm25) != null) {
                return;
            }

            LOGGER.info(String.format(
                    "[%s] Voisin : %s | Cycle : %d | PM2.5 : %.2f",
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

    private void computeCollaborativeAverage(long currentCycle) {

        CycleData cycleData = pendingCycles.get(currentCycle);

        if (cycleData == null || cycleData.localPm25 == null) {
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

        double average = total / (neighbors.size() + 1);

        LOGGER.info(String.format(
                "[%s] Cycle %d | Timestamp : %s"
                        + " | PM2.5 local : %.2f"
                        + " | Moyenne collaborative : %.2f",
                stationName,
                currentCycle,
                dataset.getTimestamp(currentCycle),
                cycleData.localPm25,
                average
        ));

        closeCycle(currentCycle);
    }

    private void closeCycle(long closedCycle) {

        lastClosedCycle = Math.max(lastClosedCycle, closedCycle);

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

            Map.Entry<Long, CycleData> entry = iterator.next();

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

        LOGGER.info("Station arretee : " + stationName);
    }
}