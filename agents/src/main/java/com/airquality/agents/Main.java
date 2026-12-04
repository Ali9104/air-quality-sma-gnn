package com.airquality.agents;

import jade.core.Runtime;
import jade.core.Profile;
import jade.core.ProfileImpl;
import jade.wrapper.AgentContainer;
import jade.wrapper.AgentController;
import jade.wrapper.StaleProxyException;

public class Main {

    public static void main(String[] args) {

        Runtime runtime = Runtime.instance();

        Profile profile = new ProfileImpl();

        profile.setParameter(Profile.GUI, "true");
        profile.setParameter(Profile.MAIN_PORT, "1100");

        AgentContainer container =
                runtime.createMainContainer(profile);

        String[] stations = {
            "Aotizhongxin",
            "Changping",
            "Dingling"
        };

        try {
        	AgentController prediction = container.createNewAgent(
        		    "Prediction",
        		    PredictionAgent.class.getName(),
        		    null
        		);

        		prediction.start();
        	AgentController coordinator =
        		    container.createNewAgent(
        		        "Coordinator",
        		        CoordinatorAgent.class.getName(),
        		        null
        		    );

        		coordinator.start();

            for (String station : stations) {

                AgentController agent =
                    container.createNewAgent(
                        station,
                        StationAgent.class.getName(),
                        null
                    );

                agent.start();
            }

        } catch (StaleProxyException e) {
            e.printStackTrace();
        }
    }
}
