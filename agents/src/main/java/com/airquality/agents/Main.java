package com.airquality.agents;

import jade.core.Runtime;
import jade.core.Profile;
import jade.core.ProfileImpl;
import jade.wrapper.AgentContainer;
import jade.wrapper.AgentController;
import jade.wrapper.StaleProxyException;

import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.logging.Level;
import java.util.logging.Logger;

public class Main {

    private static final Logger LOGGER =
            Logger.getLogger(Main.class.getName());

    public static void main(String[] args) {

        DatasetLoader dataset;

        // Chargement unique du dataset avant le demarrage de JADE.
        try {

            Path datasetPath = resolveDatasetPath(args);

            dataset = DatasetLoader.load(datasetPath);

            LOGGER.info(
                    "Dataset charge avec succes"
                            + " | Cycles disponibles : "
                            + dataset.size()
            );

        } catch (IOException | RuntimeException e) {

            LOGGER.log(
                    Level.SEVERE,
                    "Impossible de charger le dataset.",
                    e
            );

            return;
        }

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

            LOGGER.severe(
                    "Impossible de creer le conteneur JADE."
            );

            return;
        }

        try {

            // 1. Agent de prediction.
            startAgent(
                    container,
                    AgentConfig.PREDICTION_NAME,
                    PredictionAgent.class,
                    null
            );

            // 2. Coordinateur.
            startAgent(
                    container,
                    AgentConfig.COORDINATOR_NAME,
                    CoordinatorAgent.class,
                    null
            );

            // 3. Stations partageant le meme dataset.
            for (String station : AgentConfig.STATIONS) {

                startAgent(
                        container,
                        station,
                        StationAgent.class,
                        new Object[]{dataset}
                );
            }

            // 4. Horloge centrale demarree en dernier.
            startAgent(
                    container,
                    ReplayClockAgent.AGENT_NAME,
                    ReplayClockAgent.class,
                    new Object[]{dataset}
            );

            LOGGER.info(
                    "Plateforme SMA initialisee"
                            + " | Stations : "
                            + AgentConfig.EXPECTED_STATIONS
                            + " | Agents applicatifs : "
                            + (AgentConfig.EXPECTED_STATIONS + 3)
                            + " | Cycles disponibles : "
                            + dataset.size()
            );

        } catch (StaleProxyException | RuntimeException e) {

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

    // Recherche du dataset depuis Eclipse ou Maven.
    private static Path resolveDatasetPath(String[] args)
            throws IOException {

        if (args != null
                && args.length > 0
                && !args[0].isBlank()) {

            Path customPath = Path.of(args[0])
                    .toAbsolutePath()
                    .normalize();

            if (!Files.isRegularFile(customPath)
                    || !Files.isReadable(customPath)) {

                throw new IOException(
                        "Dataset introuvable : " + customPath
                );
            }

            return customPath;
        }

        Path[] candidates = {

                Path.of(
                        "data",
                        "processed",
                        "air_quality_clean.csv"
                ),

                Path.of(
                        "..",
                        "data",
                        "processed",
                        "air_quality_clean.csv"
                )
        };

        for (Path candidate : candidates) {

            Path absolutePath =
                    candidate.toAbsolutePath().normalize();

            if (Files.isRegularFile(absolutePath)
                    && Files.isReadable(absolutePath)) {

                return absolutePath;
            }
        }

        throw new IOException(
                "Fichier air_quality_clean.csv introuvable."
                        + " Repertoire courant : "
                        + Path.of("").toAbsolutePath()
        );
    }

    private static void startAgent(
            AgentContainer container,
            String name,
            Class<?> agentClass,
            Object[] arguments
    ) throws StaleProxyException {

        AgentController controller =
                container.createNewAgent(
                        name,
                        agentClass.getName(),
                        arguments
                );

        controller.start();

        LOGGER.info("Demarrage demande pour : " + name);
    }
}