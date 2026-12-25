package com.airquality.agents;

import com.fasterxml.jackson.databind.ObjectMapper;
import com.fasterxml.jackson.databind.SerializationFeature;

import java.io.BufferedWriter;
import java.io.IOException;
import java.io.UncheckedIOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.StandardCopyOption;
import java.time.Instant;
import java.util.LinkedHashMap;
import java.util.Map;
import java.util.TreeMap;
import java.util.concurrent.ConcurrentHashMap;
import java.util.concurrent.atomic.AtomicLong;

/**
 * Journal partagé par tous les agents (fichiers lus par le tableau de bord et l'analyse) :
 *   messages.jsonl   chaque message ACL envoyé (renifleur / sniffer)
 *   decisions.jsonl  chaque décision d'agent avec sa raison
 *   previsions.jsonl prévision finale de chaque station à chaque heure (évaluation)
 *   etat.json        dernier état de chaque agent (supervision)
 *   resume.json      compteurs de fin de rejeu (messages par type, décisions par type)
 * En mode --rapide, messages et décisions ne sont que comptés (fichiers trop gros sinon).
 */
public final class Journal {

    private static Journal instance;
    private static final ObjectMapper JSON = new ObjectMapper();

    private final Config config;
    private final BufferedWriter messages;
    private final BufferedWriter decisions;
    private final BufferedWriter previsions;
    private final Map<String, Object> etats = new ConcurrentHashMap<>();
    private final Map<String, AtomicLong> compteMessages = new ConcurrentHashMap<>();
    private final Map<String, AtomicLong> compteDecisions = new ConcurrentHashMap<>();
    private final long debut = System.currentTimeMillis();
    private volatile String heureCourante = "";

    private Journal(Config config) throws IOException {
        this.config = config;
        Files.createDirectories(config.sortie);
        messages = config.journalComplet ? ouvrir("messages.jsonl") : null;
        decisions = config.journalComplet ? ouvrir("decisions.jsonl") : null;
        previsions = ouvrir("previsions.jsonl");
    }

    public static synchronized Journal initialiser(Config config) throws IOException {
        instance = new Journal(config);
        return instance;
    }

    public static Journal get() {
        return instance;
    }

    private BufferedWriter ouvrir(String nom) throws IOException {
        return Files.newBufferedWriter(config.sortie.resolve(nom), StandardCharsets.UTF_8);
    }

    public static String json(Object o) {
        try {
            return JSON.writeValueAsString(o);
        } catch (IOException e) {
            throw new UncheckedIOException(e);
        }
    }

    public void setHeure(String heure) {
        heureCourante = heure;
    }

    public String heure() {
        return heureCourante;
    }

    private synchronized void ecrire(BufferedWriter w, Map<String, Object> ligne) {
        if (w == null) {
            return;
        }
        try {
            w.write(json(ligne));
            w.newLine();
            if (config.vitesseMs > 0) {
                w.flush();                   // mode démonstration : visible tout de suite
            }
        } catch (IOException e) {
            throw new UncheckedIOException(e);
        }
    }

    public void message(String emetteur, String recepteurs, String performatif,
                        String ontologie, String conversation, String contenu) {
        compteMessages.computeIfAbsent(ontologie + " " + performatif,
                k -> new AtomicLong()).incrementAndGet();
        if (messages == null) {
            return;
        }
        Map<String, Object> l = new LinkedHashMap<>();
        l.put("t", Instant.now().toString());
        l.put("heure", heureCourante);
        l.put("emetteur", emetteur);
        l.put("recepteur", recepteurs);
        l.put("type", performatif);
        l.put("ontologie", ontologie);
        l.put("conversation", conversation);
        l.put("contenu", contenu.length() > 600 ? contenu.substring(0, 600) + "…" : contenu);
        ecrire(messages, l);
    }

    public void decision(String agent, String heure, String type, Object details,
                         String raison) {
        compteDecisions.computeIfAbsent(type, k -> new AtomicLong()).incrementAndGet();
        if (decisions == null) {
            return;
        }
        Map<String, Object> l = new LinkedHashMap<>();
        l.put("t", Instant.now().toString());
        l.put("heure", heure);
        l.put("agent", agent);
        l.put("decision", type);
        l.put("details", details);
        l.put("raison", raison);
        ecrire(decisions, l);
    }

    public void prevision(Map<String, Object> ligne) {
        ecrire(previsions, ligne);
    }

    public void etat(String agent, Map<String, Object> etat) {
        etats.put(agent, etat);
    }

    /** Écriture atomique de etat.json (fichier temporaire puis renommage). */
    public synchronized void publierEtats() {
        try {
            Map<String, Object> tout = new LinkedHashMap<>();
            tout.put("t", Instant.now().toString());
            tout.put("heure", heureCourante);
            tout.put("mode", config.collaboratif ? "collaboratif" : "seul");
            tout.put("agents", new TreeMap<>(etats));
            Path tmp = config.sortie.resolve("etat.json.tmp");
            Files.writeString(tmp, json(tout), StandardCharsets.UTF_8);
            Files.move(tmp, config.sortie.resolve("etat.json"),
                    StandardCopyOption.REPLACE_EXISTING, StandardCopyOption.ATOMIC_MOVE);
        } catch (IOException e) {
            System.err.println("etat.json non écrit : " + e.getMessage());
        }
    }

    public synchronized void fermer(long heuresRejouees) {
        try {
            for (BufferedWriter w : new BufferedWriter[]{messages, decisions, previsions}) {
                if (w != null) {
                    w.close();
                }
            }
            publierEtats();
            Map<String, Object> resume = new LinkedHashMap<>();
            resume.put("mode", config.collaboratif ? "collaboratif" : "seul");
            resume.put("flux", config.flux.getFileName().toString());
            resume.put("seuil_confiance", config.seuilConfiance);
            resume.put("modele_initial", config.modeleInitial);
            resume.put("heures_rejouees", heuresRejouees);
            resume.put("duree_s", (System.currentTimeMillis() - debut) / 1000.0);
            Map<String, Long> m = new TreeMap<>();
            compteMessages.forEach((k, v) -> m.put(k, v.get()));
            Map<String, Long> d = new TreeMap<>();
            compteDecisions.forEach((k, v) -> d.put(k, v.get()));
            resume.put("messages", m);
            resume.put("decisions", d);
            Files.writeString(config.sortie.resolve("resume.json"),
                    JSON.enable(SerializationFeature.INDENT_OUTPUT).writeValueAsString(resume),
                    StandardCharsets.UTF_8);
        } catch (IOException e) {
            throw new UncheckedIOException(e);
        }
    }
}
