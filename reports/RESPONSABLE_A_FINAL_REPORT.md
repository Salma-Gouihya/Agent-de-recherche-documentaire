# Rapport final — Responsable A

## 1. Introduction

Ce rapport consolide la contribution « Données et recherche » du projet N1 :
ingestion, préparation, chunking, embeddings, base vectorielle et retrieval.
L'interface utilisateur, le LLM et la génération des réponses restent hors de
ce périmètre et relèvent du Responsable B.

## 2. Ingestion et préparation

Le pipeline partagé `document_ingestion` prend en charge les formats PDF
(PyMuPDF), TXT, CSV et HTML local. Une URL HTML n'est téléchargée que si elle
est explicitement fournie. Le pipeline normalise les espaces et caractères de
contrôle, écarte les textes vides, déduplique les contenus et conserve les
sources alternatives dans les métadonnées.

Les documents JSONL normalisés conservent `document_id`, `title`, `content`,
`source`, `section` et `document_type`, avec des métadonnées supplémentaires
de provenance (pages PDF, lignes CSV, chemins, entre autres).
`ingestion.run_ingestion` est un point d'entrée qui réutilise ce pipeline; il
n'introduit pas une deuxième implémentation des loaders.

Le corpus actif est composé de **9 documents de démonstration originaux**.
L'ingestion reproductible de `data/raw/demo/` a produit les mêmes 9 documents
que `data/processed/documents.jsonl`, sans erreur. Un fichier séparé
`data/arxiv-metadata-oai-snapshot.json` de **1 373 449 464 octets** est présent,
mais le pipeline ne le lit pas; sa provenance et son contenu n'ont pas été
audités ni ingérés.

## 3. Chunking

Les configurations évaluées au Sprint 2 étaient 300/50, 500/100 et 800/150
(taille/overlap en caractères). Le chunker préfère les limites de paragraphes,
de phrases puis de mots, et conserve l'identifiant du document, sa source, sa
section et les offsets de caractères.

La configuration retenue est **500/100** : elle produit les **22 chunks** du
corpus courant et donne les meilleurs résultats globaux avec le modèle
multilingue sur les annotations disponibles.

## 4. Embeddings

Les deux modèles Sentence Transformers ont été exécutés réellement sur CPU;
chacun produit des vecteurs de dimension **384**. Mesures du jeu annoté Sprint 2
(10 questions, Recall@5/MRR) :

| Modèle | Chunk/overlap | Chunks | Recall@5 | MRR |
|---|---:|---:|---:|---:|
| `all-MiniLM-L6-v2` | 300/50 | 39 | 0,9000 | 0,8500 |
| `all-MiniLM-L6-v2` | 500/100 | 22 | 1,0000 | 0,9250 |
| `all-MiniLM-L6-v2` | 800/150 | 16 | 1,0000 | 0,9500 |
| `paraphrase-multilingual-MiniLM-L12-v2` | 300/50 | 39 | 1,0000 | 0,8500 |
| `paraphrase-multilingual-MiniLM-L12-v2` | 500/100 | 22 | 1,0000 | 1,0000 |
| `paraphrase-multilingual-MiniLM-L12-v2` | 800/150 | 16 | 1,0000 | 0,9500 |

Le modèle retenu est
`sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2`, avec chunks
500/100 : il conserve le meilleur Recall@5 et obtient le meilleur MRR mesuré,
notamment sur les questions françaises. Les temps détaillés d'encodage et les
scores par langue figurent dans
[embedding_comparison.md](./embedding_comparison.md).

## 5. Base vectorielle

ChromaDB **1.5.9** persiste la collection `document_chunks` dans `vector_db/`,
avec l'espace de distance `cosine`. Le modèle et la dimension sont enregistrés
dans les métadonnées de la collection. Les insertions sont faites par lots;
les identifiants déjà présents sont réutilisés, et le modèle/dimension sont
vérifiés avant une recherche ou une indexation incrémentale.

Audit du corpus et de la collection persistante :

- 9 IDs de document uniques et 22 IDs de chunk uniques;
- 0 chunk vide ou dupliqué par texte dans l'artefact courant;
- 0 chunk absent de ChromaDB et 0 ID Chroma inattendu;
- 0 divergence de texte, source, titre, section ou offsets par rapport aux
  documents source;
- 0 champ de métadonnée Chroma manquant ou différent;
- vecteurs de forme **22 × 384**, tous finis, normes mesurées entre **1,0** et
  **1,00000012**;
- espace Chroma vérifié : `cosine`.

La commande `python -m retrieval.indexer --local-files-only` a été relancée sur
le corpus indexé : résultat observé **0 nouveau, 22 réutilisés**, sans charger
le modèle ni créer de doublons. `vector_db/` reste un artefact local ignoré par
Git.

## 6. Retrieval

Le point d'entrée public est :

```python
from retrieval.retriever import initialize_retriever, retrieve_documents

initialize_retriever(local_files_only=True)
results = retrieve_documents("Quels champs relient un chunk à sa source ?")
```

Le défaut est désormais **`top_k=3`**. Une valeur explicite positive peut être
fournie. Chaque résultat contient `chunk_id`, `document_id`, `text`, `title`,
`source`, `section`, `chunk_index` et `score`. Le score vaut `1 - distance`
cosinus ChromaDB : c'est une similarité, pas une probabilité ni un niveau de
confiance.

La collection vide renvoie `[]`. Une base ou collection absente déclenche
maintenant une erreur de configuration explicite au lieu d'être créée
silencieusement et présentée comme une recherche sans résultat. Les métadonnées
persistées incomplètes sont également signalées explicitement.

## 7. Évaluation

La comparaison `top_k` a utilisé les mêmes 10 questions annotées et le même
modèle chargé sur CPU. Pour les mesures de latence, le modèle a été préchauffé;
60 appels complets `Retriever.retrieve` ont été mesurés par valeur de `k`, avec
ordre des questions mélangé entre répétitions. La latence complète inclut
l'encodage de la question et la requête Chroma. La colonne « Chroma seul » est
une mesure séparée sur 100 requêtes de base par `k`, avec les embeddings de
question déjà calculés.

| top_k | Recall@k | MRR | Latence API moyenne | Chroma seul moyen | Chunks pertinents retournés / 10 questions | Résultats répétés du même document | Paires de chunks avec chevauchement |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 3 | 1,0000 | 1,0000 | 0,03461 s | 0,00291 s | 19 | 7 (0,7/question) | 5 |
| 5 | 1,0000 | 1,0000 | 0,03489 s | 0,00293 s | 23 | 17 (1,7/question) | 15 |
| 8 | 1,0000 | 1,0000 | 0,03328 s | 0,00314 s | 26 | 34 (3,4/question) | 30 |

Le Recall compte les documents pertinents distincts retrouvés dans les
`top_k`; le MRR utilise le rang du premier chunk provenant d'un document
pertinent. Les résultats redondants comptent les passages supplémentaires
provenant d'un document déjà présent. Un chevauchement est compté lorsqu'une
paire de chunks du même document partage des offsets source.

**Choix : `top_k=3`.** Il a obtenu les mêmes Recall@k et MRR que 5 et 8 sur ce
jeu, mais a retourné moins de passages répétés et moins de paires de chunks
chevauchants. L'écart de latence API observé est faible; le temps Chroma seul
croît légèrement avec `k`. Aucun résultat ne justifie de renvoyer davantage de
passages par défaut.

Les questions annotées font de 10 à 18 mots. Des sondes qualitatives avec une
question courte (`RAG?`), une formulation ambiguë, une question très longue et
une question hors corpus ont été exécutées; elles n'ont pas de labels et ne sont
donc pas incluses dans les métriques. Pour une requête hors corpus, le système
renvoie les plus proches voisins : il n'existe pas de seuil d'abstention et les
résultats ne doivent pas être interprétés comme preuve de pertinence.

## 8. Intégration

Le contrat stable et les exceptions sont détaillés dans
[INTEGRATION.md](../docs/INTEGRATION.md). Le Responsable B peut tester le
retrieval sans LLM avec :

```powershell
python -m retrieval.indexer --local-files-only
python -m retrieval.smoke_test --local-files-only --query "Quels champs relient un chunk à sa source ?" --top-k 3
```

Le smoke test émet les passages en JSON avec leur source et leurs métadonnées;
il ne génère aucune réponse. La base ou la collection doivent exister avant
l'appel à `initialize_retriever`.

## 9. Tests

Validation exécutée dans cet environnement (Python 3.14.6, CPU) :

- `python -m pytest -q` : **50 passed**, dont tests unitaires avec modèles
  contrôlés, tests de persistance sur ChromaDB réel et un test d'intégration
  avec le corpus et les embeddings réels;
- l'intégration a réindexé le corpus, vérifié le redémarrage, prouvé la
  réutilisation des 22 vecteurs et évalué les valeurs `top_k=3,5,8`;
- `python -m retrieval.evaluator --local-files-only --top-k 3` : Recall@3 =
  **1,0000**, MRR = **1,0000**, 10 questions;
- le smoke test indépendant a renvoyé trois résultats avec les sources;
- `python -m compileall -q src tests` : réussi;
- `git diff --check` : réussi.

Les tests unitaires à données contrôlées valident les contrats et erreurs; ils
ne sont pas utilisés comme preuve de pertinence. Les métriques ci-dessus
proviennent des exécutions réelles. Un avertissement de dépréciation non
bloquant provient du plugin `anyio` installé (`CallSpec2`).

L'audit des dépendances confirme l'usage des dépendances runtime déclarées
(PyMuPDF et NumPy) ainsi que des extras de test, embeddings et retrieval. Une
importation NumPy inutilisée du module de benchmark a été retirée. Le signal
Pylance non résolu `yfinance` vient d'un paquet installé hors de ce dépôt; aucun
fichier du projet ne l'importe.

## 10. Limites

- Le corpus actif est un petit jeu de démonstration de 9 documents, pas le grand
  corpus scientifique. Le fichier ArXiv présent dans `data/` n'est pas ingéré.
- Les 10 questions annotées ne suffisent pas à généraliser les scores; les
  sondes courtes, longues, ambiguës et hors corpus n'ont pas de labels.
- Le retrieval ne fait ni reranking ni recherche hybride; les mesures ne
  démontrent pas leur utilité.
- La recherche hors corpus retourne des voisins même lorsqu'aucun ne répond à
  la question. Une abstention nécessiterait un seuil calibré sur un jeu
  représentatif et n'a pas été ajoutée.
- Les URL HTML ne sont pas téléchargées automatiquement. Le test URL existant
  simule la réponse HTTP; aucune page externe n'a été récupérée pendant cette
  validation.
- L'évaluation porte sur le retrieval uniquement, pas sur la génération LLM,
  la factualité des réponses ou les citations finales.

## 11. Conclusion

La partie Responsable A est prête à être intégrée avec le Responsable B pour le
corpus local actuel : le pipeline est reproductible, l'index correspond aux
chunks et aux sources, la persistance et la réindexation sont vérifiées, et le
contrat de recherche est documenté et testable indépendamment du LLM. Le choix
`top_k=3` est justifié par les mesures disponibles, avec la réserve explicite
que ces métriques caractérisent seulement les 10 questions de démonstration.
