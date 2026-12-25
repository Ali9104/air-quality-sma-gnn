package com.airquality.agents;

import com.fasterxml.jackson.core.type.TypeReference;
import jade.core.behaviours.CyclicBehaviour;
import jade.core.behaviours.WakerBehaviour;
import jade.lang.acl.ACLMessage;
import jade.lang.acl.MessageTemplate;

import java.net.URI;
import java.net.http.HttpClient;
import java.net.http.HttpRequest;
import java.net.http.HttpResponse;
import java.time.Duration;
import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

/**
 * Accès au service de modèles Python (FastAPI). Cet agent ne décide rien : il transmet.
 *
 * Pour aller vite, il regroupe les REQUEST d'une même heure (une par station) en un seul
 * appel HTTP (/prevoir_stations). Le service traite chaque station comme si elle était
 * seule : regrouper ne mélange pas les données. Chaque station reçoit sa propre réponse.
 */
public class ServiceModelesAgent extends AgentJournalise {

    private static final long serialVersionUID = 1L;
    private static final long ATTENTE_MAX_MS = 3000;

    private HttpClient http;
    private final List<ACLMessage> lot = new ArrayList<>();
    private String heureLot;

    @Override
    protected void demarrer(Object[] args) {
        http = HttpClient.newBuilder().connectTimeout(Duration.ofSeconds(5)).build();
        MessageTemplate t = MessageTemplate.and(
                MessageTemplate.MatchPerformative(ACLMessage.REQUEST),
                MessageTemplate.MatchOntology(Config.PREVISION_LOCALE));
        addBehaviour(new CyclicBehaviour(this) {
            @Override
            public void action() {
                ACLMessage m = receive(t);
                if (m == null) {
                    block();
                    return;
                }
                recevoir(m);
            }
        });
    }

    private void recevoir(ACLMessage m) {
        String heure = (String) lire(m).get("heure");
        if (heureLot != null && !heureLot.equals(heure)) {
            traiterLot();                       // une heure nouvelle : vider l'ancien lot
        }
        if (lot.isEmpty()) {
            heureLot = heure;
            final String h = heure;
            addBehaviour(new WakerBehaviour(this, ATTENTE_MAX_MS) {
                @Override
                protected void onWake() {
                    if (h.equals(heureLot) && !lot.isEmpty()) {
                        traiterLot();           // une station n'a pas demandé : on n'attend plus
                    }
                }
            });
        }
        lot.add(m);
        if (lot.size() == config.stations.size()) {
            traiterLot();
        }
    }

    private void traiterLot() {
        List<ACLMessage> demandes = new ArrayList<>(lot);
        lot.clear();
        heureLot = null;
        List<Map<String, Object>> requetes = new ArrayList<>();
        for (ACLMessage d : demandes) {
            Map<String, Object> c = lire(d);
            Map<String, Object> r = new LinkedHashMap<>();
            r.put("station", c.get("station"));
            r.put("historique", c.get("historique"));
            requetes.add(r);
        }
        try {
            HttpRequest req = HttpRequest.newBuilder(URI.create(config.api + "/prevoir_stations"))
                    .timeout(Duration.ofSeconds(30))
                    .header("Content-Type", "application/json")
                    .POST(HttpRequest.BodyPublishers.ofString(
                            Journal.json(Map.of("requetes", requetes))))
                    .build();
            HttpResponse<String> rep = http.send(req, HttpResponse.BodyHandlers.ofString());
            if (rep.statusCode() != 200) {
                throw new IllegalStateException("HTTP " + rep.statusCode() + " : " + rep.body());
            }
            List<Map<String, Object>> reponses = JSON.readValue(rep.body(),
                    new TypeReference<List<Map<String, Object>>>() { });
            for (int i = 0; i < demandes.size(); i++) {
                repondre(demandes.get(i), ACLMessage.INFORM, reponses.get(i));
            }
        } catch (Exception e) {
            if (e instanceof InterruptedException) {
                Thread.currentThread().interrupt();
            }
            String raison = "service de modèles indisponible : " + e.getMessage();
            System.err.println("[ServiceModeles] " + raison);
            for (ACLMessage d : demandes) {
                repondre(d, ACLMessage.FAILURE, Map.of("raison", raison));
            }
        }
    }
}
