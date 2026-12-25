package com.airquality.agents;

import org.apache.commons.csv.CSVFormat;
import org.apache.commons.csv.CSVRecord;

import java.io.IOException;
import java.io.Reader;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.HashMap;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

/**
 * Flux de mesures BRUTES rejoué heure par heure (data/processed/flux_*.csv) : il simule les
 * capteurs. Valeur manquante dans le fichier = null (le capteur n'a rien envoyé).
 */
public final class Flux {

    private final List<String> heures = new ArrayList<>();
    private final Map<String, Map<String, Map<String, Object>>> parHeure = new HashMap<>();

    public Flux(Path fichier, List<String> mesures) throws IOException {
        try (Reader r = Files.newBufferedReader(fichier, StandardCharsets.UTF_8)) {
            for (CSVRecord rec : CSVFormat.DEFAULT.builder().setHeader()
                    .setSkipHeaderRecord(true).get().parse(r)) {
                String heure = rec.get("timestamp");
                Map<String, Object> m = new LinkedHashMap<>();
                m.put("timestamp", heure);
                for (String c : mesures) {
                    String v = rec.get(c);
                    m.put(c, v == null || v.isBlank() ? null : Double.valueOf(v));
                }
                String wd = rec.get("wd");
                m.put("wd", wd == null || wd.isBlank() ? null : wd);
                if (!parHeure.containsKey(heure)) {
                    heures.add(heure);
                    parHeure.put(heure, new HashMap<>());
                }
                parHeure.get(heure).put(rec.get("station"), m);
            }
        }
    }

    public List<String> heures() {
        return heures;
    }

    /** Mesure d'une station à une heure (toutes les valeurs à null si la ligne manque). */
    public Map<String, Object> mesure(String heure, String station, List<String> mesures) {
        Map<String, Object> m = parHeure.get(heure).get(station);
        if (m != null) {
            return new LinkedHashMap<>(m);
        }
        Map<String, Object> vide = new LinkedHashMap<>();
        vide.put("timestamp", heure);
        mesures.forEach(c -> vide.put(c, null));
        vide.put("wd", null);
        return vide;
    }
}
