package com.airquality.agents;

import jade.core.behaviours.CyclicBehaviour;
import jade.core.behaviours.WakerBehaviour;
import jade.lang.acl.ACLMessage;

import java.util.ArrayDeque;
import java.util.ArrayList;
import java.util.Deque;
import java.util.HashMap;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.TreeMap;

/**
 * Coordinateur.
 *
 * Perceptions : la prévision finale de chaque station, et 6 h plus tard la classe observée
 *   avec ce qu'avait prévu CHAQUE modèle individuel (les stations les calculent tous).
 * Buts : faire utiliser le modèle le plus performant en ce moment ; prévenir la ville.
 * Décisions :
 *   1. choix du modèle : celui qui a le meilleur taux de bonnes classes sur les 72
 *      dernières heures, seulement s'il dépasse le modèle actuel d'au moins 2 points et
 *      qu'aucun changement n'a eu lieu depuis 24 h (évite d'osciller) ;
 *   2. alerte ville : quand au moins 3 stations prévoient « Fortement pollué » ou pire
 *      (début et fin d'épisode annoncés une seule fois) ;
 *   3. fin d'heure : quand les 12 stations ont conclu, l'Horloge peut avancer.
 */
public class CoordinateurAgent extends AgentJournalise {

    private static final long serialVersionUID = 1L;

    private String modele;
    private final Map<String, Deque<Boolean>> resultats = new TreeMap<>();
    private final Map<String, Integer> recues = new HashMap<>();
    private final Map<String, List<String>> alertes = new HashMap<>();
    private int heuresDepuisChangement = 0;
    private boolean alerteVille = false;
    private int heuresTraitees = 0;
    private int changements = 0;
    private String derniereDecision = "démarrage";

    @Override
    protected void demarrer(Object[] args) {
        modele = config.modeleInitial;
        addBehaviour(new WakerBehaviour(this, 500) {
            @Override
            protected void onWake() {
                diffuserModele(config.modeleFixe ? "modèle choisi par l'utilisateur (fixe)"
                        : "modèle initial ; le Coordinateur en changera si un autre fait mieux");
            }
        });
        addBehaviour(new CyclicBehaviour(this) {
            @Override
            public void action() {
                ACLMessage m = receive();
                if (m == null) {
                    block();
                    return;
                }
                if (Config.PREVISION_FINALE.equals(m.getOntology())) {
                    recevoir(lire(m));
                }
            }
        });
        publierEtat();
    }

    @SuppressWarnings("unchecked")
    private void recevoir(Map<String, Object> c) {
        String heure = (String) c.get("heure");
        Map<String, Object> obs = (Map<String, Object>) c.get("observation");
        if (obs != null && obs.get("classes_modeles") != null) {
            int vraie = ((Number) obs.get("classe_observee")).intValue();
            ((Map<String, Object>) obs.get("classes_modeles")).forEach((nom, cl) -> {
                Deque<Boolean> d = resultats.computeIfAbsent(nom, k -> new ArrayDeque<>());
                d.addLast(((Number) cl).intValue() == vraie);
                while (d.size() > Config.FENETRE_SCORE_H * config.stations.size()) {
                    d.removeFirst();
                }
            });
        }
        if (Boolean.TRUE.equals(c.get("alerte"))) {
            alertes.computeIfAbsent(heure, k -> new ArrayList<>()).add((String) c.get("station"));
        }
        int n = recues.merge(heure, 1, Integer::sum);
        if (n == config.stations.size()) {
            recues.remove(heure);
            fermerHeure(heure);
        }
    }

    private void fermerHeure(String heure) {
        heuresTraitees++;
        heuresDepuisChangement++;
        choisirModele(heure);
        List<String> enAlerte = alertes.getOrDefault(heure, List.of());
        alertes.remove(heure);
        boolean seuilAtteint = enAlerte.size() >= Config.STATIONS_ALERTE_VILLE;
        if (seuilAtteint != alerteVille) {
            alerteVille = seuilAtteint;
            String raison = alerteVille
                    ? enAlerte.size() + " stations prévoient une forte pollution dans 6 h"
                    : "moins de " + Config.STATIONS_ALERTE_VILLE + " stations en alerte";
            decider(heure, alerteVille ? "alerte-ville-debut" : "alerte-ville-fin",
                    Map.of("stations", enAlerte), raison);
            envoyer(ACLMessage.INFORM, Config.ALERTE_VILLE, "alerte-" + heure,
                    Map.of("heure", heure, "active", alerteVille, "stations", enAlerte,
                            "raison", raison),
                    config.stations.toArray(new String[0]));
            derniereDecision = (alerteVille ? "alerte ville déclenchée : " : "fin d'alerte : ")
                    + raison;
        }
        publierEtat(heure, enAlerte);
        envoyer(ACLMessage.INFORM, Config.HEURE_TERMINEE, "heure-" + heure,
                Map.of("heure", heure), Config.HORLOGE);
    }

    private double score(String nom) {
        Deque<Boolean> d = resultats.get(nom);
        if (d == null || d.isEmpty()) {
            return Double.NaN;
        }
        return d.stream().filter(b -> b).count() / (double) d.size();
    }

    private void choisirModele(String heure) {
        int plein = Config.FENETRE_SCORE_H * config.stations.size();
        if (config.modeleFixe) {
            return;                       // modèle imposé par l'utilisateur (tableau de bord)
        }
        if (heuresDepuisChangement < Config.PAUSE_CHANGEMENT_H
                || resultats.getOrDefault(modele, new ArrayDeque<>()).size() < plein) {
            return;
        }
        String meilleur = modele;
        for (String nom : resultats.keySet()) {
            if (resultats.get(nom).size() >= plein && score(nom) > score(meilleur)) {
                meilleur = nom;
            }
        }
        if (!meilleur.equals(modele)
                && score(meilleur) >= score(modele) + Config.MARGE_CHANGEMENT) {
            String raison = String.format(
                    "sur les %d dernières heures : %s %.1f %% de bonnes classes contre %.1f %% "
                            + "pour %s (écart >= %.0f points)", Config.FENETRE_SCORE_H, meilleur,
                    100 * score(meilleur), 100 * score(modele), modele,
                    100 * Config.MARGE_CHANGEMENT);
            Map<String, Object> d = new LinkedHashMap<>();
            d.put("ancien", modele);
            d.put("nouveau", meilleur);
            d.put("scores", scores());
            decider(heure, "changement-modele", d, raison);
            modele = meilleur;
            heuresDepuisChangement = 0;
            changements++;
            derniereDecision = "modèle changé pour " + meilleur + " : " + raison;
            diffuserModele(raison);
        }
    }

    private Map<String, Object> scores() {
        Map<String, Object> s = new TreeMap<>();
        resultats.keySet().forEach(n -> s.put(n, Math.round(score(n) * 1000) / 1000.0));
        return s;
    }

    private void diffuserModele(String raison) {
        envoyer(ACLMessage.INFORM, Config.CHOIX_MODELE, "modele",
                Map.of("modele", modele, "raison", raison),
                config.stations.toArray(new String[0]));
    }

    private void publierEtat() {
        publierEtat(null, List.of());
    }

    private void publierEtat(String heure, List<String> enAlerte) {
        Map<String, Object> e = new LinkedHashMap<>();
        e.put("type", "coordinateur");
        e.put("heure", heure);
        e.put("modele", modele);
        e.put("modele_fixe", config.modeleFixe);
        e.put("scores_72h", scores());
        e.put("alerte_ville", alerteVille);
        e.put("stations_en_alerte", enAlerte);
        e.put("heures_traitees", heuresTraitees);
        e.put("changements_modele", changements);
        e.put("derniere_decision", derniereDecision);
        journal.etat(getLocalName(), e);
    }
}
