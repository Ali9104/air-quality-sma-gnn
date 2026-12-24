package com.airquality.agents;

import com.fasterxml.jackson.databind.JsonNode;
import com.fasterxml.jackson.databind.ObjectMapper;

import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

/**
 * Configuration du système : options de la ligne de commande + métadonnées produites par
 * le prétraitement (stations, graphe des voisins, seuils HJ 633-2012).
 *
 * Les voisins viennent du graphe de data/processed/meta.json : la même source que le GNN,
 * il n'y a plus de liste de voisins écrite à la main dans le code.
 */
public final class Config {

    // ---- noms des agents
    public static final String HORLOGE = "Horloge";
    public static final String COORDINATEUR = "Coordinateur";
    public static final String SERVICE = "ServiceModeles";

    // ---- ontologies (type de contenu des messages ACL)
    public static final String MESURE_CAPTEUR = "mesure-capteur";
    public static final String MESURE_PARTAGEE = "mesure-partagee";
    public static final String PREVISION_LOCALE = "prevision-locale";
    public static final String AIDE_PREVISION = "aide-prevision";
    public static final String PREVISION_FINALE = "prevision-finale";
    public static final String CHOIX_MODELE = "choix-modele";
    public static final String ALERTE_VILLE = "alerte-ville";
    public static final String HEURE_TERMINEE = "heure-terminee";
    public static final String FIN_REJEU = "fin-rejeu";

    // ---- règles de diagnostic des capteurs (calibrées sur le train, voir README)
    public static final double PM25_MAX = 1000.0;
    public static final int BLOCAGE_HEURES = 6;          // même valeur >= 6 h : capteur bloqué
    public static final double SAUT_MAX = 200.0;         // saut > 200 µg/m³ en 1 h (agent seul)
    public static final double ECART_FACTEUR = 3.0;      // x > 3 x médiane voisins + 100
    public static final double ECART_MARGE = 100.0;
    public static final int HISTORIQUE_H = 48;           // mémoire envoyée au service de modèles

    // ---- apprentissage de la réputation et choix du modèle
    public static final double REPUTATION_INITIALE = 0.5;
    public static final double REPUTATION_TAUX = 0.1;
    public static final int FENETRE_SCORE_H = 72;        // performance récente des modèles
    public static final double MARGE_CHANGEMENT = 0.02;  // il faut 2 points d'écart pour changer
    public static final int PAUSE_CHANGEMENT_H = 24;     // pas deux changements en moins de 24 h
    public static final int CLASSE_ALERTE = 4;           // "Fortement pollué" ou pire
    public static final int STATIONS_ALERTE_VILLE = 3;

    // ---- options (ligne de commande)
    public final Path racine;
    public final Path flux;
    public final Path sortie;
    public final boolean collaboratif;
    public final double seuilConfiance;
    public final long vitesseMs;
    public final String api;
    public final String modeleInitial;
    public final boolean gui;
    public final boolean journalComplet;
    public final int heuresMax;
    public final String port;
    public final boolean modeleFixe;

    // ---- métadonnées
    public final List<String> stations = new ArrayList<>();
    public final List<String> classes = new ArrayList<>();
    public final double[] seuils;
    public final double plancherPm25;
    public final double[][] poids;
    public final List<String> mesures = List.of("PM2.5", "PM10", "SO2", "NO2", "CO", "O3",
            "TEMP", "PRES", "DEWP", "RAIN", "WSPM");

    private Config(Map<String, String> opts) throws IOException {
        racine = trouverRacine();
        flux = racine.resolve(opts.getOrDefault("flux", "data/processed/flux_test.csv"));
        collaboratif = !"seul".equals(opts.getOrDefault("mode", "collaboratif"));
        sortie = racine.resolve(opts.getOrDefault("sortie",
                "runtime/" + (collaboratif ? "collaboratif" : "seul")));
        seuilConfiance = Double.parseDouble(opts.getOrDefault("seuil", "0.6"));
        vitesseMs = Long.parseLong(opts.getOrDefault("vitesse-ms", "1000"));
        api = opts.getOrDefault("api", "http://127.0.0.1:8000");
        modeleInitial = opts.getOrDefault("modele", "gradient_boosting");
        gui = opts.containsKey("gui");
        journalComplet = !opts.containsKey("rapide");
        heuresMax = Integer.parseInt(opts.getOrDefault("heures", "0"));
        port = opts.getOrDefault("port", "1100");
        modeleFixe = opts.containsKey("modele-fixe");

        JsonNode meta = new ObjectMapper().readTree(
                racine.resolve("data/processed/meta.json").toFile());
        meta.get("stations").forEach(s -> stations.add(s.asText()));
        meta.get("classes").forEach(c -> classes.add(c.asText()));
        seuils = new double[meta.get("seuils").size()];
        for (int i = 0; i < seuils.length; i++) {
            seuils[i] = meta.get("seuils").get(i).asDouble();
        }
        plancherPm25 = meta.get("params").get("planchers").get("PM2.5").asDouble();
        JsonNode p = meta.get("graphe").get("poids");
        poids = new double[stations.size()][stations.size()];
        for (int i = 0; i < stations.size(); i++) {
            for (int j = 0; j < stations.size(); j++) {
                poids[i][j] = p.get(i).get(j).asDouble();
            }
        }
    }

    /** Options au format --cle valeur (ou --drapeau). */
    public static Config depuisArguments(String[] args) throws IOException {
        Map<String, String> opts = new LinkedHashMap<>();
        for (int i = 0; i < args.length; i++) {
            if (!args[i].startsWith("--")) {
                throw new IllegalArgumentException("Option inattendue : " + args[i]);
            }
            String cle = args[i].substring(2);
            if (i + 1 < args.length && !args[i + 1].startsWith("--")) {
                opts.put(cle, args[++i]);
            } else {
                opts.put(cle, "");
            }
        }
        return new Config(opts);
    }

    private static Path trouverRacine() throws IOException {
        Path p = Path.of("").toAbsolutePath();
        while (p != null) {
            if (Files.isRegularFile(p.resolve("data/processed/meta.json"))) {
                return p;
            }
            p = p.getParent();
        }
        throw new IOException("data/processed/meta.json introuvable : lancer "
                + "python preprocessing/pretraitement.py depuis la racine du dépôt");
    }

    /** Voisins d'une station dans le graphe (poids > 0). */
    public List<String> voisins(String station) {
        int i = stations.indexOf(station);
        List<String> v = new ArrayList<>();
        for (int j = 0; j < stations.size(); j++) {
            if (poids[i][j] > 0) {
                v.add(stations.get(j));
            }
        }
        return v;
    }

    /** Proximité relative d'un voisin : poids du lien / poids du lien le plus fort (0..1). */
    public double proximite(String station, String voisin) {
        int i = stations.indexOf(station);
        double max = 0;
        for (double w : poids[i]) {
            max = Math.max(max, w);
        }
        return max == 0 ? 0 : poids[i][stations.indexOf(voisin)] / max;
    }

    public double poidsLien(String a, String b) {
        return poids[stations.indexOf(a)][stations.indexOf(b)];
    }

    /** Classe HJ 633-2012 d'une concentration (bornes incluses, comme np.digitize right=True). */
    public int classe(double pm25) {
        int c = 0;
        while (c < seuils.length && pm25 > seuils[c]) {
            c++;
        }
        return c;
    }
}
