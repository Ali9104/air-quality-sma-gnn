package com.airquality.agents;

import org.junit.jupiter.api.Test;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertTrue;

class ConfigTest {

    private final Config config = creer();

    private static Config creer() {
        try {
            return Config.depuisArguments(new String[]{"--mode", "seul", "--seuil", "0.5"});
        } catch (Exception e) {
            throw new IllegalStateException(e);
        }
    }

    @Test
    void options() {
        assertFalse(config.collaboratif);
        assertEquals(0.5, config.seuilConfiance);
        assertEquals(12, config.stations.size());
    }

    @Test
    void classesHj633AvecBornesIncluses() {
        // mêmes seuils que pretraitement.classe (np.digitize right=True)
        assertEquals(0, config.classe(0));
        assertEquals(0, config.classe(35));
        assertEquals(1, config.classe(35.1));
        assertEquals(2, config.classe(115));
        assertEquals(4, config.classe(250));
        assertEquals(5, config.classe(251));
    }

    @Test
    void voisinsSymetriquesEtProximiteNormalisee() {
        for (String s : config.stations) {
            assertFalse(config.voisins(s).isEmpty(), s + " sans voisine");
            double max = 0;
            for (String v : config.voisins(s)) {
                assertTrue(config.voisins(v).contains(s), "lien non symétrique " + s + "-" + v);
                max = Math.max(max, config.proximite(s, v));
            }
            assertEquals(1.0, max, 1e-9);
        }
    }
}
