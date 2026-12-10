package com.airquality.agents;

import jade.core.Agent;
import jade.core.AID;
import jade.core.behaviours.TickerBehaviour;
import jade.lang.acl.ACLMessage;

import java.util.logging.Logger;

public class ReplayClockAgent extends Agent {

    private static final long serialVersionUID = 1L;

    private static final Logger LOGGER =
            Logger.getLogger(ReplayClockAgent.class.getName());

    public static final String AGENT_NAME = "ReplayClock";

    public static final String ONTOLOGY_REPLAY_TICK =
            "replay-tick";

    public static final String ONTOLOGY_REPLAY_END =
            "replay-end";

    private DatasetLoader dataset;

    private long cycle = 0;

    @Override
    protected void setup() {

        Object[] args = getArguments();

        if (args == null
                || args.length != 1
                || !(args[0] instanceof DatasetLoader loader)) {

            LOGGER.severe(
                    "[Horloge] Dataset absent ou invalide."
            );

            doDelete();
            return;
        }

        dataset = loader;

        if (dataset.size() == 0) {

            LOGGER.severe("[Horloge] Dataset vide.");

            doDelete();
            return;
        }

        LOGGER.info(
                "[Horloge] Rejeu initialise"
                        + " | Cycles disponibles : "
                        + dataset.size()
                        + " | Intervalle : "
                        + AgentConfig.MEASUREMENT_INTERVAL_MS
                        + " ms"
        );

        startReplayBehaviour();
    }

    // ==========================================
    // HORLOGE CENTRALE
    // ==========================================

    private void startReplayBehaviour() {

        addBehaviour(new TickerBehaviour(
                this,
                AgentConfig.MEASUREMENT_INTERVAL_MS
        ) {

            @Override
            protected void onTick() {

                if (!dataset.hasCycle(cycle + 1)) {

                    finishReplay();

                    stop();
                    myAgent.doDelete();

                    return;
                }

                cycle++;

                DatasetLoader.Frame frame =
                        dataset.getFrame(cycle);

                broadcastTick(cycle, frame);

                LOGGER.info(
                        "[Horloge] Cycle " + cycle
                                + "/" + dataset.size()
                                + " | Timestamp : "
                                + frame.timestamp()
                );
            }
        });
    }

    // ==========================================
    // SYNCHRONISATION DES STATIONS
    // ==========================================

    private void broadcastTick(
            long currentCycle,
            DatasetLoader.Frame frame
    ) {

        ACLMessage message =
                new ACLMessage(ACLMessage.INFORM);

        addStationReceivers(message);

        message.setOntology(ONTOLOGY_REPLAY_TICK);

        message.setConversationId(
                "cycle-" + currentCycle
        );

        message.setContent(
                currentCycle + "," + frame.timestamp()
        );

        send(message);
    }

    private void addStationReceivers(
            ACLMessage message
    ) {

        for (String station : AgentConfig.STATIONS) {

            message.addReceiver(
                    new AID(station, AID.ISLOCALNAME)
            );
        }
    }

    // ==========================================
    // FIN DU REJEU
    // ==========================================

    private void finishReplay() {

        ACLMessage message =
                new ACLMessage(ACLMessage.INFORM);

        addStationReceivers(message);

        message.setOntology(ONTOLOGY_REPLAY_END);

        message.setConversationId("replay-end");

        message.setContent(String.valueOf(cycle));

        send(message);

        LOGGER.info(
                "[Horloge] Fin du dataset"
                        + " | Cycles diffuses : " + cycle
        );
    }

    @Override
    protected void takeDown() {

        LOGGER.info(
                "[Horloge] Agent arrete"
                        + " | Dernier cycle : " + cycle
        );
    }
}