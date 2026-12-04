package com.airquality.agents;

import jade.core.Agent;
import jade.core.behaviours.CyclicBehaviour;
import jade.lang.acl.ACLMessage;
import jade.lang.acl.MessageTemplate;

public class PredictionAgent extends Agent {

    private static final long serialVersionUID = 1L;

    @Override
    protected void setup() {

        System.out.println(
            "Agent de prediction actif : " + getLocalName()
        );

        addBehaviour(new CyclicBehaviour(this) {

            @Override
            public void action() {

                MessageTemplate template = MessageTemplate.and(
                    MessageTemplate.MatchPerformative(ACLMessage.INFORM),
                    MessageTemplate.MatchOntology("prediction-request")
                );

                ACLMessage message = receive(template);

                if (message != null) {

                    System.out.println(
                        "[Prediction] Donnees recues : "
                        + message.getContent()
                    );

                } else {
                    block();
                }
            }
        });
    }

    @Override
    protected void takeDown() {

        System.out.println("Agent de prediction arrete.");
    }
}