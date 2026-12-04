
package com.airquality.agents;

import jade.core.Agent;
import jade.core.AID;
import jade.core.behaviours.OneShotBehaviour;
import jade.lang.acl.ACLMessage;

import java.util.logging.Logger;

public class TestAgent extends Agent {

    private static final long serialVersionUID = 1L;

    private static final Logger LOGGER =
            Logger.getLogger(TestAgent.class.getName());

    @Override
    protected void setup() {

        LOGGER.info("=== DEBUT DES TESTS DE ROBUSTESSE ===");

        addBehaviour(new OneShotBehaviour(this) {

            @Override
            public void action() {

                // Test 1 : station inconnue
                sendTestMessage(
                        AgentConfig.COORDINATOR_NAME,
                        AgentConfig.ONTOLOGY_STATION_MEASUREMENT,
                        "999,45.0,60.0,22.0,50.0",
                        "cycle-999",
                        "Station inconnue"
                );

                // Test 2 : voisin non autorise
                sendTestMessage(
                        AgentConfig.STATIONS.get(0),
                        AgentConfig.ONTOLOGY_NEIGHBOR_MEASUREMENT,
                        "999,50.0",
                        "cycle-999",
                        "Voisin non autorise"
                );

                // Test 3 : faux coordinateur
                sendTestMessage(
                        AgentConfig.PREDICTION_NAME,
                        AgentConfig.ONTOLOGY_PREDICTION_REQUEST,
                        "999;fake-data",
                        "cycle-999",
                        "Coordinateur non autorise"
                );

                LOGGER.info("=== FIN DES ENVOIS DE TEST ===");

                doDelete();
            }
        });
    }

    private void sendTestMessage(
            String receiver,
            String ontology,
            String content,
            String conversationId,
            String testName
    ) {

        ACLMessage message =
                new ACLMessage(ACLMessage.INFORM);

        message.addReceiver(
                new AID(receiver, AID.ISLOCALNAME)
        );

        message.setOntology(ontology);

        message.setContent(content);

        message.setConversationId(conversationId);

        send(message);

        LOGGER.info("[TEST] Message envoye : " + testName);
    }
}
