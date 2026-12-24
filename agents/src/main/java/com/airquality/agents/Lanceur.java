package com.airquality.agents;

import jade.core.Profile;
import jade.core.ProfileImpl;
import jade.core.Runtime;
import jade.wrapper.AgentContainer;

import java.net.URI;
import java.net.http.HttpClient;
import java.net.http.HttpRequest;
import java.net.http.HttpResponse;
import java.time.Duration;

/**
 * Point d'entrée : démarre la plateforme JADE et les agents.
 *
 *   mvn -q -f agents/pom.xml compile exec:java -Dexec.args="--mode collaboratif"
 *
 * Options :
 *   --flux FICHIER        flux rejoué (défaut data/processed/flux_test.csv)
 *   --mode seul|collaboratif  (défaut collaboratif)
 *   --seuil 0.6           confiance en dessous de laquelle une station demande de l'aide
 *   --vitesse-ms 1000     durée réelle d'une heure simulée (0 = au plus vite)
 *   --modele NOM          modèle initial (défaut gradient_boosting)
 *   --modele-fixe         le Coordinateur ne change jamais de modèle
 *   --sortie DOSSIER      journaux (défaut runtime/<mode>)
 *   --heures N            ne rejouer que N heures
 *   --rapide              ne pas écrire chaque message (expériences longues)
 *   --gui                 interface JADE (RMA, renifleur JADE)
 *   --api URL             service de modèles (défaut http://127.0.0.1:8000)
 *   --port 1100           port de la plateforme JADE (plusieurs rejeux en parallèle)
 */
public final class Lanceur {

    private static AgentContainer conteneur;

    private Lanceur() {
    }

    public static void main(String[] args) throws Exception {
        Config config = Config.depuisArguments(args);
        verifierService(config);
        Flux flux = new Flux(config.flux, config.mesures);
        Journal.initialiser(config);
        System.out.printf("Flux %s : %d heures | mode %s | seuil %.2f | sortie %s%n",
                config.flux.getFileName(), flux.heures().size(),
                config.collaboratif ? "collaboratif" : "seul", config.seuilConfiance,
                config.sortie);

        Profile profil = new ProfileImpl();
        profil.setParameter(Profile.GUI, String.valueOf(config.gui));
        profil.setParameter(Profile.MAIN_PORT, config.port);
        profil.setParameter("nomtp", "true");     // pas de port HTTP externe : tout est local
        conteneur = Runtime.instance().createMainContainer(profil);
        Object[] base = {config};
        conteneur.createNewAgent(Config.SERVICE, ServiceModelesAgent.class.getName(), base)
                .start();
        conteneur.createNewAgent(Config.COORDINATEUR, CoordinateurAgent.class.getName(), base)
                .start();
        for (String s : config.stations) {
            conteneur.createNewAgent(s, StationAgent.class.getName(), base).start();
        }
        conteneur.createNewAgent(Config.HORLOGE, HorlogeAgent.class.getName(),
                new Object[]{config, flux}).start();
    }

    private static void verifierService(Config config) {
        try {
            HttpResponse<String> r = HttpClient.newHttpClient().send(
                    HttpRequest.newBuilder(URI.create(config.api + "/sante"))
                            .timeout(Duration.ofSeconds(5)).build(),
                    HttpResponse.BodyHandlers.ofString());
            if (r.statusCode() != 200) {
                throw new IllegalStateException("HTTP " + r.statusCode());
            }
        } catch (Exception e) {
            System.err.println("Service de modèles injoignable sur " + config.api
                    + " : lancer d'abord  uvicorn api.main:app --port 8000");
            System.exit(1);
        }
    }

    /** Appelé par l'Horloge à la fin du rejeu. */
    public static void terminer(long heures) {
        Journal.get().fermer(heures);
        System.out.println("Journaux écrits. Arrêt de la plateforme.");
        new Thread(() -> {
            try {
                Thread.sleep(500);
                conteneur.kill();
            } catch (Exception ignore) {
                // arrêt de toute façon
            }
            System.exit(0);
        }).start();
    }
}
