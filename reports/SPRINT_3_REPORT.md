# Rapport Sprint 3 — Base vectorielle et retrieval

## Architecture

- **Stockage** : collection ChromaDB persistante `document_chunks` dans
  `vector_db/`, espace HNSW `cosine`. Le répertoire est ignoré par Git afin de
  ne pas versionner la base générée.
- **Indexation** : `python -m retrieval.indexer` charge
  `data/processed/chunks.json`, valide les métadonnées, calcule les embeddings
  par lots et utilise `upsert`. Les identifiants déjà présents sont exclus du
  calcul; un changement de modèle ou de dimension est refusé. La suppression
  requiert `--reset --confirm-reset`.
- **Modèle** : `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2`,
  dimension réellement rapportée de **384**, sur CPU. Le même modèle sert à
  indexer les chunks et à encoder les questions.
- **Recherche** : `retrieve_documents(query, top_k=5)` vérifie la question,
  encode le texte, interroge Chroma puis retourne les passages et leurs
  métadonnées. Le modèle est chargé paresseusement. Les erreurs de configuration,
  de modèle et de base sont levées explicitement.
- **Score** : Chroma est configuré en distance cosinus. Le champ `score` vaut
  `1 - distance`, soit la similarité cosinus; ce n'est pas une probabilité ni un
  niveau de confiance. Les distances brutes ne sont pas présentées comme des
  scores de pertinence.

## Indexation réelle

| Mesure | Résultat observé |
|---|---:|
| Documents traités disponibles | 9 |
| Chunks demandés / indexés | 22 / 22 |
| Dimension d'embedding | 384 |
| Nouvelle indexation immédiate | 0 nouveau, 22 réutilisés |
| Persistance après fermeture / réouverture | vérifiée |

Le deuxième lancement de l'indexeur n'a pas rechargé le modèle : il a signalé
`0 new, 22 reused`. Le test d'intégration a également fermé puis rouvert une
collection temporaire et vérifié la recherche après réouverture.

## Évaluation de pertinence réelle

Évaluation exécutée sur les **10 questions annotées** du corpus, sans mocks et
avec le modèle réellement en cache. Temps de recherche mesuré après le
chargement du modèle, pour l'ensemble des questions.

| Groupe | Questions | Recall@5 | MRR |
|---|---:|---:|---:|
| Anglais | 5 | 1.0000 | 1.0000 |
| Français | 5 | 1.0000 | 1.0000 |
| **Total** | **10** | **1.0000** | **1.0000** |

- Temps cumulé des dix recherches : **0.353461 s** (environ **0.035346 s**
  par question), mesuré sur cette machine.
- Chaque question a retrouvé au moins un document pertinent dans son top 5;
  le premier document pertinent était au rang 1 pour les dix questions.
- Les résultats enregistrés incluent l'identifiant du chunk et du document,
  titre, source, section, texte, rang et similarité. La recherche d'intégration
  confirme que les sources correspondent aux documents ingérés.
- Une recherche manuelle via l'API publique a aussi renvoyé trois passages,
  avec leurs sources et leurs scores; le document annoté était présent dans les
  premiers résultats.

Le rapport par question, avec passages, documents, sources, sections et scores,
est disponible dans [retrieval_evaluation.md](./retrieval_evaluation.md).

## Validation logicielle

- `python -m pytest -q` : **40 tests passés**, y compris le test d'intégration
  avec le corpus, le vrai modèle et ChromaDB.
- `python -m compileall -q src tests` : réussi.
- `git diff --check` : réussi.
- Versions contrôlées dans l'environnement : Python 3.14.6, ChromaDB 1.5.9,
  Sentence Transformers 5.7.0.
- Le test complet affiche un avertissement de dépréciation provenant du plugin
  `anyio` installé (`CallSpec2`); il ne fait pas échouer les tests.
- L'indexation et l'évaluation ont été exécutées en mode `--local-files-only`;
  aucun téléchargement de modèle ni appel API externe n'a été requis.

## Fichiers Sprint 3

- `src/retrieval/config.py`, `vector_store.py`, `indexer.py`, `retriever.py`,
  `evaluator.py` et `__init__.py`.
- `tests/test_vector_store.py`, `tests/test_indexer.py`,
  `tests/test_retriever.py` et `tests/test_retrieval_integration.py`;
  `tests/test_processing.py` couvre aussi la compatibilité des API de dimension.
- `docs/INTEGRATION.md` décrit le contrat destiné à l'intégration de Salma.
- `reports/retrieval_evaluation.md` contient les résultats réellement mesurés.
- `pyproject.toml` ajoute l'extra ChromaDB et `pytest.ini` enregistre le marqueur
  d'intégration. `.gitignore` exclut `vector_db/`.

## Limites et verdict

Les neuf documents sont un corpus de démonstration et les dix questions sont un
petit jeu annoté manuellement. Les métriques parfaites valident le chemin
technique de bout en bout sur ces données; elles ne démontrent pas une
performance générale ou scientifique. Le retrieval retourne des chunks, donc
plusieurs rangs peuvent provenir du même document. L'évaluation ne mesure pas la
qualité de génération d'un LLM ni l'exactitude des citations finales.

**Verdict : Sprint 3 validé pour le corpus local de démonstration.** L'indexation
persistante, sa réouverture, la réutilisation des vecteurs, l'API publique, les
recherches réelles et les tests ont été exécutés. Une évaluation à plus grande
échelle reste nécessaire avant toute conclusion sur un corpus de production.
