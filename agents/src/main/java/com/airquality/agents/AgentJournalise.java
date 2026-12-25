package com.airquality.agents;

import com.fasterxml.jackson.core.type.TypeReference;
import com.fasterxml.jackson.databind.ObjectMapper;
import jade.core.AID;
import jade.core.Agent;
import jade.lang.acl.ACLMessage;

import java.io.IOException;
import java.util.ArrayList;
import java.util.Iterator;
import java.util.List;
import java.util.Map;

/**
 * Base commune : tout message envoyé et toute décision passent par le Journal, ce qui
 * alimente le renifleur et la supervision du tableau de bord.
 */
public abstract class AgentJournalise extends Agent {

    private static final long serialVersionUID = 1L;
    protected static final ObjectMapper JSON = new ObjectMapper();

    protected Config config;
    protected Journal journal;

    @Override
    protected void setup() {
        Object[] args = getArguments();
        config = (Config) args[0];
        journal = Journal.get();
        demarrer(args);
    }

    /** Initialisation propre à chaque agent. */
    protected abstract void demarrer(Object[] args);

    protected ACLMessage nouveau(int performatif, String ontologie, String conversation,
                                 Object contenu, String... destinataires) {
        ACLMessage m = new ACLMessage(performatif);
        m.setOntology(ontologie);
        m.setConversationId(conversation);
        m.setLanguage("json");
        m.setContent(contenu instanceof String s ? s : Journal.json(contenu));
        for (String d : destinataires) {
            m.addReceiver(new AID(d, AID.ISLOCALNAME));
        }
        return m;
    }

    /** Envoie un message et l'inscrit au journal (expéditeur, destinataires, type, contenu). */
    protected void envoyer(ACLMessage m) {
        List<String> noms = new ArrayList<>();
        Iterator<?> it = m.getAllReceiver();
        while (it.hasNext()) {
            noms.add(((AID) it.next()).getLocalName());
        }
        journal.message(getLocalName(), String.join(",", noms),
                ACLMessage.getPerformative(m.getPerformative()), m.getOntology(),
                m.getConversationId(), m.getContent());
        send(m);
    }

    protected void envoyer(int performatif, String ontologie, String conversation,
                           Object contenu, String... destinataires) {
        envoyer(nouveau(performatif, ontologie, conversation, contenu, destinataires));
    }

    protected void repondre(ACLMessage recu, int performatif, Object contenu) {
        ACLMessage r = recu.createReply();
        r.setPerformative(performatif);
        r.setLanguage("json");
        r.setContent(contenu instanceof String s ? s : Journal.json(contenu));
        envoyer(r);
    }

    protected void decider(String heure, String type, Object details, String raison) {
        journal.decision(getLocalName(), heure, type, details, raison);
    }

    protected static Map<String, Object> lire(ACLMessage m) {
        try {
            return JSON.readValue(m.getContent(), new TypeReference<Map<String, Object>>() { });
        } catch (IOException e) {
            throw new IllegalArgumentException("Contenu JSON invalide : " + m.getContent(), e);
        }
    }
}
