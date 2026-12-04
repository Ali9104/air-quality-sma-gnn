package com.airquality.agents;

import jade.core.Agent;
import jade.core.behaviours.CyclicBehaviour;
import jade.lang.acl.ACLMessage;
import jade.lang.acl.MessageTemplate;

import java.util.HashMap;
import java.util.Map;
import jade.core.AID;
import java.util.StringJoiner;

public class CoordinatorAgent extends Agent {

    private static final long serialVersionUID = 1L;

    private static final int EXPECTED_STATIONS = 3;

    private final Map<Long, Map<String, double[]>> collections =
            new HashMap<>();

    @Override
    protected void setup() {

        System.out.println("Coordinateur actif : " + getLocalName());

        addBehaviour(new CyclicBehaviour(this) {

            @Override
            public void action() {

                ACLMessage message = receive(
                    MessageTemplate.MatchPerformative(ACLMessage.INFORM)
                );

                if (message != null) {

                    String station =
                        message.getSender().getLocalName();

                    String[] values =
                        message.getContent().split(",");

                    if (values.length != 5) {
                        return;
                    }

                    try {

                        long cycle = Long.parseLong(values[0]);

                        double[] data = new double[4];

                        for (int i = 0; i < 4; i++) {
                            data[i] = Double.parseDouble(values[i + 1]);
                        }

                        Map<String, double[]> measurements =
                            collections.computeIfAbsent(
                                cycle, k -> new HashMap<>()
                            );

                        measurements.put(station, data);

                        System.out.println(
                            "[Coordinateur] Cycle " + cycle
                            + " | Station : " + station
                            + " (" + measurements.size()
                            + "/" + EXPECTED_STATIONS + ")"
                        );

                        if (measurements.size() == EXPECTED_STATIONS) {

                            aggregateMeasurements(cycle, measurements);

                            sendToPrediction(cycle, measurements);

                            collections.remove(cycle);
                        }

                    } catch (NumberFormatException e) {
                        System.err.println("Donnees invalides : " + station);
                    }

                } else {
                    block();
                }
            }
        });
    }

    private void aggregateMeasurements(
        long cycle, Map<String, double[]> measurements
    ) {

        double totalPm25 = 0;

        for (double[] data : measurements.values()) {
            totalPm25 += data[0];
        }

        double averagePm25 =
            totalPm25 / measurements.size();

        System.out.println("==============================");

        System.out.println(
            "[Coordinateur] Cycle " + cycle + " complet"
        );

        System.out.printf(
            "[Coordinateur] PM2.5 moyen : %.2f%n",
            averagePm25
        );

        System.out.println("==============================");
    }
    private void sendToPrediction(
    	    long cycle,
    	    Map<String, double[]> measurements
    	) {

    	    StringJoiner content = new StringJoiner(";");

    	    content.add(String.valueOf(cycle));

    	    for (String station : new String[]{
    	        "Aotizhongxin", "Changping", "Dingling"
    	    }) {

    	        double[] data = measurements.get(station);

    	        content.add(
    	            station + "," +
    	            data[0] + "," +
    	            data[1] + "," +
    	            data[2] + "," +
    	            data[3]
    	        );
    	    }

    	    ACLMessage message = new ACLMessage(ACLMessage.INFORM);

    	    message.addReceiver(
    	        new AID("Prediction", AID.ISLOCALNAME)
    	    );

    	    message.setOntology("prediction-request");

    	    message.setContent(content.toString());

    	    send(message);

    	    System.out.println(
    	        "[Coordinateur] Cycle " + cycle
    	        + " transmis au PredictionAgent"
    	    );
    	}

    @Override
    protected void takeDown() {
        System.out.println("Coordinateur arrete.");
    }
}
