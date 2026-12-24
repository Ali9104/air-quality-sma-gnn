package com.airquality.agents;

import jade.core.behaviours.CyclicBehaviour;
import jade.lang.acl.ACLMessage;

import java.time.LocalDateTime;
import java.time.format.DateTimeFormatter;
import java.util.ArrayDeque;
import java.util.ArrayList;
import java.util.Collections;
import java.util.Deque;
import java.util.HashMap;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

/**
 * Agent d'une station de mesure.
 *
 * Perceptions : sa mesure brute de l'heure (capteur), les mesures partagées par ses
 *   voisines, la réponse du service de modèles, les propositions des voisines, le choix
 *   de modèle du Coordinateur, et 6 h plus tard la classe réellement observée.
 * But : donner la meilleure prévision de la classe de qualité d'air à +6 h pour sa zone,
 *   avec une confiance honnête, et signaler les pollutions fortes.
 * Décisions, chaque heure :
 *   1. diagnostic du capteur (muet, hors bornes, figé, saut brutal ; écart aux voisines
 *      en mode collaboratif) ;
 *   2. si le capteur est défaillant : remplacer la valeur par la moyenne pondérée des
 *      voisines (collaboratif) ou l'écarter (seul) ;
 *   3. prévision locale (modèle individuel choisi par le Coordinateur), confiance =
 *      probabilité de la classe prévue ;
 *   4. si la confiance est sous le seuil ou le capteur défaillant (collaboratif) :
 *      appel à propositions aux voisines puis vote pondéré
 *      (confiance x proximité x réputation) ;
 *   5. mise à jour de la réputation des voisines quand la vérité arrive (6 h après) ;
 *   6. alerte si la classe prévue est « Fortement pollué » ou pire.
 */
public class StationAgent extends AgentJournalise {

    private static final long serialVersionUID = 1L;
    private static final DateTimeFormatter FORMAT =
            DateTimeFormatter.ofPattern("yyyy-MM-dd HH:mm:ss");

    private String station;
    private List<String> voisins;
    private String modele;
    private final Map<String, Double> reputation = new HashMap<>();
    private final Deque<Map<String, Object>> historique = new ArrayDeque<>();

    // diagnostic
    private Double derniereBrute;
    private int repetitions;

    // heure en cours
    private String heure;
    private Map<String, Object> mesure;
    private Double pm25Brut;
    private Double pm25Retenu;
    private boolean defaillant;
    private String raisonCapteur = "";
    private boolean localPret;
    private double[] probasLocales;
    private double confianceLocale;
    private Map<String, Object> classesModeles = Map.of();
    private boolean aideEnCours;
    private final Map<String, Map<String, Object>> propositions = new LinkedHashMap<>();
    private final List<String> refus = new ArrayList<>();
    private final Map<String, Map<String, Map<String, Object>>> partages = new HashMap<>();
    private final Map<String, List<ACLMessage>> cfpEnAttente = new HashMap<>();
    private Map<String, Object> derniereFinale = Map.of();

    // mémoire des 6 dernières heures, pour apprendre quand la vérité arrive
    private final Map<String, Map<String, Object>> memoire = new HashMap<>();
    private int observations;
    private int justesLocales;
    private int justesFinales;
    private String derniereDecision = "démarrage";

    @Override
    protected void demarrer(Object[] args) {
        station = getLocalName();
        voisins = config.voisins(station);
        modele = config.modeleInitial;
        voisins.forEach(v -> reputation.put(v, Config.REPUTATION_INITIALE));
        publierEtat();
        addBehaviour(new CyclicBehaviour(this) {
            @Override
            public void action() {
                ACLMessage m = receive();
                if (m == null) {
                    block();
                    return;
                }
                traiter(m);
            }
        });
    }

    private void traiter(ACLMessage m) {
        String ont = m.getOntology();
        int perf = m.getPerformative();
        if (Config.MESURE_CAPTEUR.equals(ont)) {
            nouvelleHeure(lire(m));
        } else if (Config.MESURE_PARTAGEE.equals(ont)) {
            Map<String, Object> c = lire(m);
            partages.computeIfAbsent((String) c.get("heure"), k -> new HashMap<>())
                    .put(m.getSender().getLocalName(), c);
            if (mesure != null && c.get("heure").equals(heure)) {
                verifierPartagesComplets();
            }
        } else if (Config.PREVISION_LOCALE.equals(ont)) {
            previsionLocale(m);
        } else if (Config.AIDE_PREVISION.equals(ont) && perf == ACLMessage.CFP) {
            String h = (String) lire(m).get("heure");
            cfpEnAttente.computeIfAbsent(h, k -> new ArrayList<>()).add(m);
            if (h.equals(heure) && localPret) {
                repondreAppels();
            }
        } else if (Config.AIDE_PREVISION.equals(ont)
                && (perf == ACLMessage.PROPOSE || perf == ACLMessage.REFUSE)) {
            reponseAide(m);
        } else if (Config.CHOIX_MODELE.equals(ont)) {
            Map<String, Object> c = lire(m);
            if (!c.get("modele").equals(modele)) {
                decider(heure, "changement-modele", c,
                        "consigne du Coordinateur : " + c.get("raison"));
            }
            modele = (String) c.get("modele");
        }
        // ACCEPT/REJECT_PROPOSAL, alerte-ville, fin-rejeu : information seulement
    }

    // ------------------------------------------------------------------ 1. mesure + diagnostic
    @SuppressWarnings("unchecked")
    private void nouvelleHeure(Map<String, Object> contenu) {
        heure = (String) contenu.get("heure");
        mesure = new LinkedHashMap<>((Map<String, Object>) contenu.get("mesure"));
        localPret = false;
        mesureTraitee = false;
        aideEnCours = false;
        propositions.clear();
        refus.clear();
        pm25Brut = nombre(mesure.get("PM2.5"));
        diagnostiquer();
        if (config.collaboratif) {
            Map<String, Object> partage = new LinkedHashMap<>();
            partage.put("heure", heure);
            partage.put("station", station);
            partage.put("PM2.5", defaillant ? null : pm25Brut);
            partage.put("fiable", !defaillant);
            envoyer(ACLMessage.INFORM, Config.MESURE_PARTAGEE, "partage-" + heure, partage,
                    voisins.toArray(new String[0]));
            verifierPartagesComplets();
        } else {
            mesureRetenue();
        }
    }

    private void diagnostiquer() {
        defaillant = false;
        raisonCapteur = "";
        if (pm25Brut == null) {
            signaler("aucune valeur reçue (capteur muet)");
            derniereBrute = null;
            repetitions = 0;
            return;
        }
        if (pm25Brut < 0 || pm25Brut > Config.PM25_MAX) {
            signaler(String.format("valeur hors bornes physiques (%.0f µg/m³)", pm25Brut));
        }
        repetitions = pm25Brut.equals(derniereBrute) ? repetitions + 1 : 1;
        if (!defaillant && repetitions >= Config.BLOCAGE_HEURES && pm25Brut > config.plancherPm25) {
            signaler(String.format("valeur figée à %.0f depuis %d h", pm25Brut, repetitions));
        }
        if (!defaillant && derniereBrute != null
                && Math.abs(pm25Brut - derniereBrute) > Config.SAUT_MAX) {
            signaler(String.format("saut brutal de %.0f µg/m³ en 1 h",
                    Math.abs(pm25Brut - derniereBrute)));
        }
        derniereBrute = pm25Brut;
    }

    private void signaler(String raison) {
        defaillant = true;
        raisonCapteur = raison;
    }

    private void verifierPartagesComplets() {
        Map<String, Map<String, Object>> recus = partages.getOrDefault(heure, Map.of());
        if (recus.keySet().containsAll(voisins) && !mesureTraitee) {
            mesureRetenue();
        }
    }

    private boolean mesureTraitee;

    /** 2. Valeur retenue : la mesure, ou un remplacement si le capteur est défaillant. */
    private void mesureRetenue() {
        mesureTraitee = true;
        Map<String, Map<String, Object>> recus = partages.getOrDefault(heure, Map.of());
        if (config.collaboratif && !defaillant && pm25Brut != null) {
            List<Double> v = new ArrayList<>();
            recus.values().forEach(c -> {
                Double x = nombre(c.get("PM2.5"));
                if (x != null) {
                    v.add(x);
                }
            });
            if (v.size() >= 2) {
                double med = mediane(v);
                if (pm25Brut > Config.ECART_FACTEUR * med + Config.ECART_MARGE) {
                    signaler(String.format("écart aux voisines : %.0f contre une médiane de %.0f",
                            pm25Brut, med));
                }
            }
        }
        pm25Retenu = defaillant ? null : pm25Brut;
        if (defaillant) {
            if (config.collaboratif) {
                double somme = 0;
                double poids = 0;
                List<String> sources = new ArrayList<>();
                for (Map.Entry<String, Map<String, Object>> e : recus.entrySet()) {
                    Double x = nombre(e.getValue().get("PM2.5"));
                    if (x != null) {
                        double w = config.poidsLien(station, e.getKey());
                        somme += w * x;
                        poids += w;
                        sources.add(e.getKey());
                    }
                }
                if (poids > 0) {
                    pm25Retenu = somme / poids;
                    decider(heure, "remplacement-valeur",
                            Map.of("brut", String.valueOf(pm25Brut), "remplace_par",
                                    Math.round(pm25Retenu), "voisines", sources),
                            "capteur défaillant (" + raisonCapteur
                                    + ") : moyenne des voisines pondérée par la proximité");
                } else {
                    decider(heure, "valeur-ecartee", Map.of("brut", String.valueOf(pm25Brut)),
                            raisonCapteur + " ; aucune voisine fiable pour la remplacer");
                }
            } else {
                decider(heure, "valeur-ecartee", Map.of("brut", String.valueOf(pm25Brut)),
                        "capteur défaillant (" + raisonCapteur + ") : valeur ignorée, "
                                + "le service comblera le trou avec mon propre historique");
            }
        }
        mesure.put("PM2.5", pm25Retenu);
        historique.addLast(mesure);
        while (historique.size() > Config.HISTORIQUE_H) {
            historique.removeFirst();
        }
        partages.remove(heure);
        apprendre();
        if (historique.size() < 24) {                   // pas encore 24 h de mémoire
            pm25Retenu = null;
            envoyer(ACLMessage.INFORM, Config.PREVISION_FINALE, "finale-" + heure,
                    Map.of("heure", heure, "station", station, "statut", "historique insuffisant"),
                    Config.COORDINATEUR);
            return;
        }
        Map<String, Object> demande = new LinkedHashMap<>();
        demande.put("heure", heure);
        demande.put("station", station);
        demande.put("historique", new ArrayList<>(historique));
        envoyer(ACLMessage.REQUEST, Config.PREVISION_LOCALE, "locale-" + heure + "-" + station,
                demande, Config.SERVICE);
    }

    // ------------------------------------------------------------------ 5. apprentissage
    /** La mesure de maintenant est la vérité de la prévision faite il y a 6 h. */
    @SuppressWarnings("unchecked")
    private void apprendre() {
        String passe = decaler(heure, -6);
        Map<String, Object> memo = memoire.remove(passe);
        memoire.keySet().removeIf(h -> h.compareTo(decaler(heure, -12)) < 0);
        if (memo == null || defaillant || pm25Brut == null) {
            return;                                    // vérité inconnue ou douteuse
        }
        int observee = config.classe(pm25Brut);
        observations++;
        if (((Number) memo.get("classe_locale")).intValue() == observee) {
            justesLocales++;
        }
        if (((Number) memo.get("classe_finale")).intValue() == observee) {
            justesFinales++;
        }
        Map<String, Object> obs = new LinkedHashMap<>();
        obs.put("heure_prevue", passe);
        obs.put("classe_observee", observee);
        obs.put("classes_modeles", memo.get("classes_modeles"));
        memo.put("observation", obs);
        derniereObservation = obs;
        Map<String, Integer> props = (Map<String, Integer>) memo.get("propositions");
        if (props != null && !props.isEmpty()) {
            Map<String, Object> maj = new LinkedHashMap<>();
            for (Map.Entry<String, Integer> e : props.entrySet()) {
                double avant = reputation.get(e.getKey());
                double juste = e.getValue() == observee ? 1.0 : 0.0;
                double apres = avant + Config.REPUTATION_TAUX * (juste - avant);
                reputation.put(e.getKey(), apres);
                maj.put(e.getKey(), Math.round(apres * 1000) / 1000.0);
            }
            decider(heure, "reputation", maj, String.format(
                    "vérité de %s : classe %s ; réputation +10 %% vers 1 si la voisine avait "
                            + "proposé la bonne classe, vers 0 sinon",
                    passe, config.classes.get(observee)));
        }
    }

    private Map<String, Object> derniereObservation;

    // ------------------------------------------------------------------ 3. prévision locale
    @SuppressWarnings("unchecked")
    private void previsionLocale(ACLMessage m) {
        if (m.getPerformative() == ACLMessage.FAILURE) {
            double[] p = new double[config.classes.size()];
            p[config.classe(dernierPm25Connu())] = 1.0;
            probasLocales = p;
            confianceLocale = 0.0;
            classesModeles = Map.of();
            decider(heure, "repli-persistance", Map.of(),
                    "service de modèles indisponible : classe actuelle, confiance nulle");
        } else {
            Map<String, Object> c = lire(m);
            Map<String, List<Number>> probas = (Map<String, List<Number>>) c.get("probas");
            List<Number> p = probas.getOrDefault(modele, probas.get(config.modeleInitial));
            probasLocales = p.stream().mapToDouble(Number::doubleValue).toArray();
            confianceLocale = max(probasLocales);
            classesModeles = (Map<String, Object>) c.get("classes");
        }
        localPret = true;
        repondreAppels();
        boolean demander = config.collaboratif && !voisins.isEmpty()
                && (confianceLocale < config.seuilConfiance || defaillant);
        if (demander) {
            aideEnCours = true;
            String raison = defaillant
                    ? "capteur défaillant (" + raisonCapteur + ")"
                    : String.format("confiance %.2f < seuil %.2f", confianceLocale,
                            config.seuilConfiance);
            decider(heure, "demande-aide", Map.of("voisines", voisins,
                    "classe_locale", config.classes.get(argmax(probasLocales))), raison);
            envoyer(ACLMessage.CFP, Config.AIDE_PREVISION, "aide-" + heure + "-" + station,
                    Map.of("heure", heure, "station", station), voisins.toArray(new String[0]));
        } else {
            conclure(probasLocales, List.of());
        }
    }

    private double dernierPm25Connu() {
        List<Map<String, Object>> h = new ArrayList<>(historique);
        Collections.reverse(h);
        for (Map<String, Object> l : h) {
            Double x = nombre(l.get("PM2.5"));
            if (x != null) {
                return x;
            }
        }
        return 0;
    }

    /** Réponse aux appels à propositions des voisines (avec ma prévision LOCALE). */
    private void repondreAppels() {
        List<ACLMessage> appels = cfpEnAttente.remove(heure);
        cfpEnAttente.keySet().removeIf(h -> h.compareTo(heure) < 0);
        if (appels == null) {
            return;
        }
        for (ACLMessage a : appels) {
            if (defaillant) {
                repondre(a, ACLMessage.REFUSE, Map.of("heure", heure,
                        "raison", "mon capteur est défaillant (" + raisonCapteur + ")"));
            } else {
                Map<String, Object> prop = new LinkedHashMap<>();
                prop.put("heure", heure);
                prop.put("station", station);
                prop.put("classe", argmax(probasLocales));
                prop.put("confiance", arrondi(confianceLocale));
                prop.put("probas", arrondis(probasLocales));
                repondre(a, ACLMessage.PROPOSE, prop);
            }
        }
    }

    // ------------------------------------------------------------------ 4. vote pondéré
    private void reponseAide(ACLMessage m) {
        Map<String, Object> c = lire(m);
        if (!aideEnCours || !heure.equals(c.get("heure"))) {
            return;
        }
        String v = m.getSender().getLocalName();
        if (m.getPerformative() == ACLMessage.PROPOSE) {
            propositions.put(v, c);
        } else {
            refus.add(v);
        }
        if (propositions.size() + refus.size() < voisins.size()) {
            return;
        }
        aideEnCours = false;
        double wSoi = confianceLocale * (defaillant ? 0.5 : 1.0);
        double[] p = new double[probasLocales.length];
        double total = wSoi;
        for (int k = 0; k < p.length; k++) {
            p[k] = wSoi * probasLocales[k];
        }
        List<Map<String, Object>> votants = new ArrayList<>();
        votants.add(Map.of("station", station, "poids", arrondi(wSoi)));
        for (Map.Entry<String, Map<String, Object>> e : propositions.entrySet()) {
            String j = e.getKey();
            double conf = ((Number) e.getValue().get("confiance")).doubleValue();
            double w = conf * config.proximite(station, j) * reputation.get(j);
            @SuppressWarnings("unchecked")
            List<Number> pj = (List<Number>) e.getValue().get("probas");
            for (int k = 0; k < p.length; k++) {
                p[k] += w * pj.get(k).doubleValue();
            }
            total += w;
            votants.add(Map.of("station", j, "poids", arrondi(w)));
            ACLMessage acc = nouveau(ACLMessage.ACCEPT_PROPOSAL, Config.AIDE_PREVISION,
                    "aide-" + heure + "-" + station,
                    Map.of("heure", heure, "poids", arrondi(w)), j);
            envoyer(acc);
        }
        if (total > 0) {
            for (int k = 0; k < p.length; k++) {
                p[k] /= total;
            }
        } else {
            p = probasLocales;
        }
        int avant = argmax(probasLocales);
        int apres = argmax(p);
        decider(heure, "vote-pondere", Map.of("votants", votants, "refus", refus,
                        "classe_locale", config.classes.get(avant),
                        "classe_finale", config.classes.get(apres)),
                avant == apres ? "le vote confirme ma prévision locale"
                        : "le vote change ma prévision : " + config.classes.get(avant) + " -> "
                        + config.classes.get(apres));
        conclure(p, votants);
    }

    // ------------------------------------------------------------------ 6. prévision finale
    private void conclure(double[] p, List<Map<String, Object>> votants) {
        int classe = argmax(p);
        double confiance = max(p);
        boolean alerte = classe >= Config.CLASSE_ALERTE;
        if (alerte) {
            decider(heure, "alerte", Map.of("classe", config.classes.get(classe)),
                    String.format("classe prévue à +6 h : %s (confiance %.2f)",
                            config.classes.get(classe), confiance));
        }
        Map<String, Integer> props = new LinkedHashMap<>();
        propositions.forEach((j, c) -> props.put(j, ((Number) c.get("classe")).intValue()));
        Map<String, Object> memo = new HashMap<>();
        memo.put("classe_locale", argmax(probasLocales));
        memo.put("classe_finale", classe);
        memo.put("classes_modeles", classesModeles);
        memo.put("propositions", props);
        memoire.put(heure, memo);

        Map<String, Object> f = new LinkedHashMap<>();
        f.put("heure", heure);
        f.put("station", station);
        f.put("mode", config.collaboratif ? "collaboratif" : "seul");
        f.put("modele", modele);
        f.put("classe", classe);
        f.put("confiance", arrondi(confiance));
        f.put("probas", arrondis(p));
        f.put("classe_locale", argmax(probasLocales));
        f.put("confiance_locale", arrondi(confianceLocale));
        f.put("aide", !votants.isEmpty());
        f.put("votants", votants);
        f.put("capteur", defaillant ? "defaillant" : "ok");
        f.put("raison_capteur", raisonCapteur);
        f.put("pm25_brut", pm25Brut);
        f.put("pm25_retenu", pm25Retenu == null ? null : arrondi(pm25Retenu));
        f.put("alerte", alerte);
        journal.prevision(f);

        Map<String, Object> msg = new LinkedHashMap<>(f);
        msg.remove("probas");
        msg.put("observation", derniereObservation);
        derniereObservation = null;
        envoyer(ACLMessage.INFORM, Config.PREVISION_FINALE, "finale-" + heure, msg,
                Config.COORDINATEUR);
        derniereFinale = f;
        derniereDecision = !votants.isEmpty() ? "vote pondéré avec " + (votants.size() - 1)
                + " voisine(s)" : "prévision locale conservée";
        pm25Retenu = null;
        publierEtat();
    }

    private void publierEtat() {
        Map<String, Object> e = new LinkedHashMap<>();
        e.put("type", "station");
        e.put("heure", heure);
        e.put("modele", modele);
        e.put("capteur", defaillant ? "defaillant" : "ok");
        e.put("raison_capteur", raisonCapteur);
        e.put("pm25_brut", pm25Brut);
        e.put("derniere_prevision", derniereFinale);
        e.put("derniere_decision", derniereDecision);
        Map<String, Object> rep = new LinkedHashMap<>();
        reputation.forEach((k, v) -> rep.put(k, arrondi(v)));
        e.put("reputation_voisines", rep);
        e.put("observations", observations);
        e.put("taux_juste_local", observations == 0 ? null : arrondi(justesLocales / (double) observations));
        e.put("taux_juste_final", observations == 0 ? null : arrondi(justesFinales / (double) observations));
        journal.etat(station, e);
    }

    // ------------------------------------------------------------------ outils
    private static Double nombre(Object o) {
        return o == null ? null : ((Number) o).doubleValue();
    }

    private static double mediane(List<Double> v) {
        List<Double> s = new ArrayList<>(v);
        Collections.sort(s);
        int n = s.size();
        return n % 2 == 1 ? s.get(n / 2) : (s.get(n / 2 - 1) + s.get(n / 2)) / 2;
    }

    private static int argmax(double[] p) {
        int k = 0;
        for (int i = 1; i < p.length; i++) {
            if (p[i] > p[k]) {
                k = i;
            }
        }
        return k;
    }

    private static double max(double[] p) {
        return p[argmax(p)];
    }

    private static double arrondi(double x) {
        return Math.round(x * 1000) / 1000.0;
    }

    private static List<Double> arrondis(double[] p) {
        List<Double> l = new ArrayList<>();
        for (double x : p) {
            l.add(arrondi(x));
        }
        return l;
    }

    private static String decaler(String heure, int h) {
        return LocalDateTime.parse(heure, FORMAT).plusHours(h).format(FORMAT);
    }
}
