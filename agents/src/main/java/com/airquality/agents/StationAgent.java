package com.airquality.agents;

import jade.core.Agent;
import jade.core.behaviours.TickerBehaviour;
import java.util.Random;
import jade.core.AID;
import jade.lang.acl.ACLMessage;	
import jade.core.behaviours.CyclicBehaviour;
import jade.lang.acl.MessageTemplate;
public class StationAgent extends Agent {

    private static final long serialVersionUID = 1L;

    private String stationName;
    private long cycle = 0;
    private final Random random = new Random();
    private String[] neighbors;

    @Override
    protected void setup() {

        stationName = getLocalName();
        switch (stationName) {

        case "Aotizhongxin":
            neighbors = new String[]{"Changping"};
            break;

        case "Changping":
            neighbors = new String[]{"Aotizhongxin", "Dingling"};
            break;

        case "Dingling":
            neighbors = new String[]{"Changping"};
            break;

        default:
            neighbors = new String[0];
    }

        System.out.println("Station active : " + stationName);

        addBehaviour(new TickerBehaviour(this, 5000) {

            @Override
            protected void onTick() {
            	cycle++;
                double pm25 = 10 + random.nextDouble() * 140;
                double pm10 = pm25 + random.nextDouble() * 60;
                double temperature = 5 + random.nextDouble() * 30;
                double humidity = 20 + random.nextDouble() * 70;

                System.out.printf(
                    "[%s] PM2.5: %.2f | PM10: %.2f | TEMP: %.2f | HUM: %.2f%n",
                    stationName, pm25, pm10, temperature, humidity
                );
                ACLMessage message = new ACLMessage(ACLMessage.INFORM);

                message.addReceiver(
                    new AID("Coordinator", AID.ISLOCALNAME)
                );
                message.setContent(
                	    cycle + "," + pm25 + "," + pm10 + ","
                	    + temperature + "," + humidity
                	);

                send(message);
                for (String neighbor : neighbors) {

                    ACLMessage neighborMessage =
                        new ACLMessage(ACLMessage.INFORM);

                    neighborMessage.addReceiver(
                        new AID(neighbor, AID.ISLOCALNAME)
                    );

                    neighborMessage.setOntology("neighbor-measurement");

                    neighborMessage.setContent(
                        cycle + "," + pm25
                    );

                    send(neighborMessage);
                }
            }
        });
        addBehaviour(new CyclicBehaviour(this) {

            @Override
            public void action() {

                MessageTemplate template = MessageTemplate.and(
                    MessageTemplate.MatchPerformative(ACLMessage.INFORM),
                    MessageTemplate.MatchOntology("neighbor-measurement")
                );

                ACLMessage message = receive(template);

                if (message != null) {

                    String sender =
                        message.getSender().getLocalName();

                    String[] values =
                        message.getContent().split(",");

                    if (values.length != 2) {
                        return;
                    }

                    try {

                        long receivedCycle = Long.parseLong(values[0]);

                        double neighborPm25 = Double.parseDouble(values[1]);

                        System.out.printf(
                            "[%s] Voisin : %s | Cycle : %d | PM2.5 : %.2f%n",
                            stationName, sender, receivedCycle, neighborPm25
                        );

                    } catch (NumberFormatException e) {
                        System.err.println("Message voisin invalide");
                    }

                } else {
                    block();
                }
            }
        });

    }

    @Override
    protected void takeDown() {
        System.out.println("Station arretee : " + stationName);
    }
}
