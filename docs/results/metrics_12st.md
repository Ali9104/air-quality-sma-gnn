Test : 61703 points valides, 2016-07-24 -> 2017-02-28  (12 stations)

| Modele | MAE (ug/m3) | RMSE (ug/m3) | R2 |
|---|---|---|---|
| Persistance | 10.80 | 21.58 | 0.946 |
| MLP (individuel) | 10.93 ± 0.15 | 21.50 ± 0.33 | 0.946 ± 0.002 |
| GCN simple | 14.65 ± 0.19 | 26.51 ± 0.19 | 0.918 ± 0.001 |
| GCN + skip | 10.58 ± 0.03 | 20.57 ± 0.07 | 0.951 ± 0.000 |

Moyenne ± ecart-type sur 5 graines (persistance : deterministe).

Differences entre modeles deployes (IC 95 % bootstrap par jours ; negatif = le premier est meilleur) :

| Comparaison | Δ MAE (ug/m3) | IC 95 % | Δ RMSE (ug/m3) | IC 95 % |
|---|---|---|---|---|
| mlp - persistence | -0.03 | [-0.11, +0.04] | -0.30 | [-0.47, -0.13] |
| gcn - mlp | +3.84 | [+3.20, +4.52] | +5.21 | [+4.07, +6.37] |
| gcn_skip - mlp | -0.22 | [-0.29, -0.14] | -0.70 | [-0.83, -0.56] |
| gcn_skip - gcn | -4.05 | [-4.71, -3.47] | -5.91 | [-7.09, -4.78] |
