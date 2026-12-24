"""Modèles de prédiction de la classe de qualité d'air (HJ 633-2012) à +6 h.

- references : persistance et gradient boosting (modèle classique)
- reseaux    : LSTM (individuel) et GNN temporel (collaboratif)
- federe     : apprentissage fédéré FedAvg (chaque station est un client)
- entrainer  : entraînement + sélection sur la validation (n'utilise jamais le test)
- evaluer    : évaluation finale sur le test, choix du modèle par défaut
- prediction : interface commune utilisée par l'API et les agents
"""
