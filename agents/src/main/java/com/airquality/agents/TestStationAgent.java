
package com.airquality.agents;

import jade.core.Agent;
import jade.core.AID;
import jade.core.behaviours.OneShotBehaviour;
import jade.lang.acl.ACLMessage;

import java.util.logging.Logger;

public class TestStationAgent extends Agent {

    private static final long serialVersionUID = 1L;

    private static final Logger LOGGER =
            Logger.getLogger(TestStationAgent.class.getName());

    @Override
    protected void setup() {

        addBehaviour(new OneShotBehaviour(this) {

            @Override
            public void action() {

                LOGGER.info("=== TESTS DE VALIDATION ===");

                // Test 1 : PM2.5 negatif
                sendMeasurement(
                        "1,-50.0,80.0,22.0,50.0",
                        "cycle-1",
                        "PM2.5 negatif"
                );

                // Test 2 : humidite invalide
                sendMeasurement(
                        "1,50.0,80.0,22.0,150.0",
                        "cycle-1",
                        "Humidite superieure a 100"
                );

                // Test 3 : valeur non numerique
                sendMeasurement(
                        "1,abc,80.0,22.0,50.0",
                        "cycle-1",
                        "Valeur non numerique"
                );

                // Test 4 : valeur NaN
                sendMeasurement(
                        "1,NaN,80.0,22.0,50.0",
                        "cycle-1",
                        "Valeur NaN"
                );

                // Test 5 : message incomplet
                sendMeasurement(
                        "1,50.0,80.0",
                        "cycle-1",
                        "Message incomplet"
                );

                // Test 6 : identifiant incoherent
                sendMeasurement(
                        "1,50.0,80.0,22.0,50.0",
                        "cycle-999",
                        "Conversation ID incoherent"
                );

                // Test 7 : mesure valide
                sendMeasurement(
                        "1,50.0,80.0,22.0,50.0",
                        "cycle-1",
                        "Mesure valide"
                );

                // Test 8 : doublon
                sendMeasurement(
                        "1,50.0,80.0,22.0,50.0",
                        "cycle-1",
                        "Mesure dupliquee"
                );

                LOGGER.info("=== FIN DES TESTS ===");

                doDelete();
            }
        });
    }

    private void sendMeasurement(
            String content,
            String conversationId,
            String testName
    ) {

        ACLMessage message =
                new ACLMessage(ACLMessage.INFORM);

        message.addReceiver(
                new AID(
                        AgentConfig.COORDINATOR_NAME,
                        AID.ISLOCALNAME
                )
        );

        message.setOntology(
                AgentConfig.ONTOLOGY_STATION_MEASUREMENT
        );

        message.setConversationId(conversationId);
        message.setContent(content);

        send(message);

        LOGGER.info("[TEST] " + testName);
    }
}
