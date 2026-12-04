
package com.airquality.agents;

import jade.core.Runtime;
import jade.core.Profile;
import jade.core.ProfileImpl;
import jade.wrapper.AgentContainer;
import jade.wrapper.AgentController;
import jade.wrapper.StaleProxyException;

import java.util.logging.Level;
import java.util.logging.Logger;

public class Main {

    private static final Logger LOGGER =
            Logger.getLogger(Main.class.getName());

    public static void main(String[] args) {

        Runtime runtime = Runtime.instance();

        Profile profile = new ProfileImpl();

        profile.setParameter(
                Profile.GUI,
                String.valueOf(AgentConfig.GUI_ENABLED)
        );

        profile.setParameter(
                Profile.MAIN_PORT,
                AgentConfig.MAIN_PORT
        );

        AgentContainer container =
                runtime.createMainContainer(profile);

        if (container == null) {
            LOGGER.severe("Impossible de creer le conteneur JADE.");
            return;
        }

        try {

            startAgent(
                    container,
                    AgentConfig.PREDICTION_NAME,
                    PredictionAgent.class
            );

            startAgent(
                    container,
                    AgentConfig.COORDINATOR_NAME,
                    CoordinatorAgent.class
            );

            for (String station : AgentConfig.STATIONS) {

                startAgent(
                        container,
                        station,
                        StationAgent.class
                );
            }
            

            LOGGER.info(
                    "Plateforme SMA initialisee : "
                    + (AgentConfig.EXPECTED_STATIONS + 2)
                    + " agents applicatifs demarres."
            );

        } catch (StaleProxyException e) {

            LOGGER.log(
                    Level.SEVERE,
                    "Erreur lors du demarrage des agents.",
                    e
            );

            try {
                container.kill();
            } catch (StaleProxyException shutdownError) {
                LOGGER.log(
                        Level.SEVERE,
                        "Erreur lors de l'arret du conteneur.",
                        shutdownError
                );
            }
        }
    }

    private static void startAgent(
            AgentContainer container,
            String name,
            Class<?> agentClass
    ) throws StaleProxyException {

        AgentController controller =
                container.createNewAgent(
                        name,
                        agentClass.getName(),
                        null
                );

        controller.start();

        LOGGER.info("Demarrage demande pour : " + name);
    }
}
