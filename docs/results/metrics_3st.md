Test : 15383 points valides, 2016-07-24 -> 2017-02-28  (3 stations)

| Modele | MAE (ug/m3) | RMSE (ug/m3) | R2 |
|---|---|---|---|
| Persistance | 10.16 | 19.77 | 0.944 |
| MLP (individuel) | 10.30 ± 0.12 | 19.59 ± 0.14 | 0.945 ± 0.001 |
| GCN simple | 14.22 ± 0.17 | 25.92 ± 0.19 | 0.904 ± 0.001 |
| GCN + skip | 10.09 ± 0.05 | 19.13 ± 0.05 | 0.947 ± 0.000 |

Moyenne ± ecart-type sur 5 graines (persistance : deterministe).

Differences entre modeles deployes (IC 95 % bootstrap par jours ; negatif = le premier est meilleur) :

| Comparaison | Δ MAE (ug/m3) | IC 95 % | Δ RMSE (ug/m3) | IC 95 % |
|---|---|---|---|---|
| mlp - persistence | +0.04 | [-0.08, +0.17] | -0.30 | [-0.55, -0.01] |
| gcn - mlp | +3.88 | [+3.16, +4.59] | +6.24 | [+4.67, +7.91] |
| gcn_skip - mlp | -0.10 | [-0.20, +0.00] | -0.30 | [-0.49, -0.13] |
| gcn_skip - gcn | -3.98 | [-4.70, -3.33] | -6.54 | [-8.16, -4.89] |
