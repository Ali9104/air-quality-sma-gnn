package com.airquality.agents;

import jade.core.behaviours.CyclicBehaviour;
import jade.core.behaviours.OneShotBehaviour;
import jade.core.behaviours.WakerBehaviour;
import jade.lang.acl.ACLMessage;
import jade.lang.acl.MessageTemplate;

import java.util.List;
import java.util.Map;

/**
 * Horloge de SIMULATION : rejoue le flux de test heure par heure. Elle joue le rôle des
 * capteurs (chaque station reçoit sa mesure brute de l'heure) et attend que le
 * Coordinateur annonce la fin de l'heure (toutes les prévisions reçues) avant de passer
 * à la suivante. vitesse-ms = durée réelle minimale d'une heure simulée (0 = au plus vite).
 */
public class HorlogeAgent extends AgentJournalise {

    private static final long serialVersionUID = 1L;
    private Flux flux;
    private List<String> heures;
    private int index = 0;
    private long debutHeure;

    @Override
    protected void demarrer(Object[] args) {
        flux = (Flux) args[1];
        heures = flux.heures();
        if (config.heuresMax > 0 && config.heuresMax < heures.size()) {
            heures = heures.subList(0, config.heuresMax);
        }
        addBehaviour(new WakerBehaviour(this, 1500) {      // laisse les agents démarrer
            @Override
            protected void onWake() {
                tic();
            }
        });
        MessageTemplate fin = MessageTemplate.MatchOntology(Config.HEURE_TERMINEE);
        addBehaviour(new CyclicBehaviour(this) {
            @Override
            public void action() {
                ACLMessage m = receive(fin);
                if (m == null) {
                    block();
                    return;
                }
                heureTerminee();
            }
        });
    }

    private void tic() {
        String heure = heures.get(index);
        journal.setHeure(heure);
        debutHeure = System.currentTimeMillis();
        for (String s : config.stations) {
            Map<String, Object> mesure = flux.mesure(heure, s, config.mesures);
            envoyer(ACLMessage.INFORM, Config.MESURE_CAPTEUR, "heure-" + heure,
                    Map.of("heure", heure, "mesure", mesure), s);
        }
        if (index % 500 == 0) {
            System.out.printf("[Horloge] %s (%d/%d)%n", heure, index + 1, heures.size());
        }
    }

    private void heureTerminee() {
        if (config.journalComplet) {
            journal.publierEtats();
        }
        index++;
        if (index >= heures.size()) {
            addBehaviour(new OneShotBehaviour(this) {
                @Override
                public void action() {
                    finir();
                }
            });
            return;
        }
        long attente = config.vitesseMs - (System.currentTimeMillis() - debutHeure);
        if (attente <= 0) {
            tic();
        } else {
            addBehaviour(new WakerBehaviour(this, attente) {
                @Override
                protected void onWake() {
                    tic();
                }
            });
        }
    }

    private void finir() {
        String[] tous = new String[config.stations.size() + 2];
        for (int i = 0; i < config.stations.size(); i++) {
            tous[i] = config.stations.get(i);
        }
        tous[tous.length - 2] = Config.COORDINATEUR;
        tous[tous.length - 1] = Config.SERVICE;
        envoyer(ACLMessage.INFORM, Config.FIN_REJEU, "fin", Map.of("heures", heures.size()),
                tous);
        System.out.printf("[Horloge] fin du rejeu : %d heures%n", heures.size());
        Lanceur.terminer(heures.size());
    }
}
