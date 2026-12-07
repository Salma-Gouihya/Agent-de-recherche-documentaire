# Agent de recherche documentaire

> Assistant IA capable de répondre en langage naturel à des questions sur un corpus documentaire, en citant ses sources et en s'abstenant lorsque l'information est absente (architecture RAG).

## 1. Contexte

Les chercheurs, étudiants et ingénieurs doivent consulter un grand nombre de documents (articles, PDF, rapports, notes) pour trouver une information précise. Cette recherche manuelle est longue et fastidieuse.

Les grands modèles de langage (LLM) savent répondre à des questions en langage naturel, mais ils ne connaissent pas les documents propres à l'utilisateur et peuvent **inventer des réponses** (hallucinations). L'approche **RAG** (*Retrieval-Augmented Generation*) répond à ce problème : l'agent recherche d'abord les passages pertinents dans une base documentaire locale, puis le LLM rédige sa réponse **uniquement à partir de ces extraits**.

## 2. Problématique

> Comment permettre à un utilisateur d'interroger en langage naturel un ensemble de documents et d'obtenir des réponses **fiables, précises et sourcées**, tout en limitant les hallucinations du LLM et en refusant de répondre hors corpus ?

Questions techniques sous-jacentes :
- Comment ingérer et découper des documents hétérogènes tout en conservant leur traçabilité ?
- Quel modèle d'embeddings et quelle taille de passage privilégier pour retrouver des extraits pertinents en français et en anglais ?
- Comment vérifier que les citations affichées correspondent bien aux passages réellement retrouvés et empêcher le modèle d'inventer des références ?

## 3. Données et jeu d'évaluation

Le projet distingue clairement les **données documentaires** (qui constituent la base de connaissances interrogée) et le **jeu d'évaluation** (qui sert à mesurer la qualité de la recherche) :

### Corpus documentaire actif (`data/raw/demo/`)

- **Contenu :** corpus de démonstration composé de **6 fichiers** originaux (`chunking.txt`, `rag_workflow.txt`, `vector_search.txt`, `knowledge_notes.csv`, `evaluation_protocol.pdf`, `ingestion_traceability.pdf`).
- **Artefacts générés localement (ignorés par Git) :**
  - `data/processed/documents.jsonl` : **9 documents** normalisés issus de l'ingestion (1 entrée par fichier TXT, 1 entrée par page PDF, 1 entrée par ligne CSV).
  - `data/processed/chunks.json` : **22 chunks** obtenus avec la configuration retenue (`chunk_size=500`, `overlap=100`), conservant identifiant, titre, source, section et offsets.
- **Rôle :** fournir les passages textuels et leurs métadonnées de provenance indexés dans ChromaDB pour répondre aux questions des utilisateurs.

### Jeu de questions d'évaluation (`data/evaluation/questions.json`)

- **Contenu :** **10 questions annotées** manuellement (**5 en français**, **5 en anglais**), associées aux identifiants de documents pertinents (`relevant_document_ids`) issus du corpus de démonstration.
- **Rôle :** évaluer objectivement la qualité du module de recherche (Recall@k, MRR, latence) et comparer les modèles d'embeddings ainsi que les tailles de découpage sur des critères mesurables.

### Fichier ArXiv et cadrage initial

- Le fichier `data/arxiv-metadata-oai-snapshot.json` (environ 1,34 Go, suivi via Git LFS dans `.gitattributes`) est présent dans le dépôt, mais **il n'est référencé par aucun module Python et n'est pas exploité dans le pipeline actuel**.
- Le dataset Kaggle initialement envisagé lors du cadrage du projet n'est **pas** le corpus utilisé par l'application actuelle, qui repose sur le corpus de démonstration décrit ci-dessus.

## 4. Objectifs

**Objectif général :** concevoir et livrer une application complète de recherche documentaire basée sur une architecture RAG, modulaire, testable et traçable.

**Objectifs spécifiques :**
1. Ingérer, nettoyer et dédupliquer des documents multi-formats (PDF, TXT, CSV, HTML).
2. Découper les textes en passages et comparer des modèles d'embeddings et configurations de chunking.
3. Indexer les vecteurs et leurs métadonnées dans une base vectorielle ChromaDB persistante.
4. Retrouver les passages les plus pertinents pour une question via recherche sémantique cosinus.
5. Générer une réponse avec Gemini fondée uniquement sur les passages retenus, avec citations associées aux passages réellement retrouvés et abstention contrôlée.
6. Exposer le pipeline via une API FastAPI et une interface web Streamlit découplée.
7. Valider l'ensemble par des tests automatisés `pytest` et des rapports reproductibles.

## 5. Fonctionnalités implémentées et évolutions futures

### Fonctionnalités implémentées

1. **Ingestion multi-formats :** chargement de fichiers PDF (PyMuPDF), TXT, CSV et HTML locaux, ainsi que de pages HTML accessibles via HTTP(S).
2. **Nettoyage et déduplication :** normalisation des espaces et caractères de contrôle, suppression des contenus vides et fusion des doublons avec conservation des `duplicate_sources`.
3. **Découpage en chunks configurable :** découpage respectant en priorité les fins de paragraphes, de phrases puis de mots, avec `chunk_size` et `overlap` paramétrables et conservation de la provenance.
4. **Génération d'embeddings :** encodage vectoriel normalisé L2 via Sentence Transformers (`paraphrase-multilingual-MiniLM-L12-v2`, dimension 384).
5. **Comparaison de modèles et configurations de chunking :** benchmark automatisé (`src/processing/benchmark.py`) comparant plusieurs tailles de chunks et les deux modèles `sentence-transformers/all-MiniLM-L6-v2` et `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` ; seul le modèle multilingue (`paraphrase-multilingual-MiniLM-L12-v2`) est retenu et utilisé dans le pipeline actuel.
6. **Indexation et recherche vectorielle ChromaDB :** stockage persistant dans `vector_db/` (collection `document_chunks`, espace `cosine`), indexation incrémentale sans doublons et recherche `retrieve_documents(query, top_k=3)`.
7. **Évaluation du retrieval :** calcul de Recall@5 / Recall@k et MRR par langue avec génération de rapports dans `reports/`.
8. **Génération de réponses avec Gemini :** intégration du SDK officiel `google-genai` (`GeminiClient`) avec gestion des erreurs API, réseau, configuration et réponses vides.
9. **Citations des sources et extraits :** balisage `[S1]`, `[S2]`, ..., association aux métadonnées ChromaDB (`title`, `source_name`, `section`, `score`, `excerpt`) et suppression des balises inventées.
10. **Seuil de pertinence, abstention et protection du prompt :** filtrage configurable (`RAG_MIN_RELEVANCE_SCORE=0.35`), message exact d'abstention (`« Je ne trouve pas cette information dans les documents fournis. »`) lorsque l'information est absente ou non citée, réponses partielles explicites lorsque seule une partie de la question est documentée, et protection contre les prompt injections dans les extraits.
11. **API FastAPI :** endpoints `GET /health` et `POST /ask` validés par Pydantic (`api/schemas.py`, `api/main.py`).
12. **Interface Streamlit :** application web (`ui/app.py`) communiquant exclusivement avec FastAPI via HTTP (`ui/client.py`, `httpx`), permettant de saisir une question, régler `top_k` et le seuil, et consulter la réponse, les sources et les erreurs éventuelles.

### Évolutions futures (non implémentées)

- Résumé automatique des documents retrouvés.
- Exploitation et indexation du fichier `data/arxiv-metadata-oai-snapshot.json` ou de nouveaux corpus scientifiques volumineux.
- Historique conversationnel (questions de suivi).
- Téléversement dynamique de nouveaux documents PDF depuis l'interface web.
- Filtrage des résultats par thème ou par section.

## 6. Architecture

L'application suit un pipeline séquentiel découplé en deux grandes phases (préparation/indexation hors ligne puis interrogation en ligne) :

```
Ingestion ──► Nettoyage ──► Chunking ──► Embeddings ──► ChromaDB
                                                            │
                                                            ▼
Streamlit (ui/) ◄──► FastAPI (api/) ◄──► RagPipeline ◄── Retrieval
                                              │
                                              ▼
                                 Seuil + Prompt + Gemini ──► Citations / Abstention
```

- **Couche Données & Recherche (`src/document_ingestion/`, `src/ingestion/`, `src/processing/`, `src/retrieval/`) :** prépare le corpus, calcule les embeddings et expose `initialize_retriever()`, `retrieve_documents()` et `close_retriever()` selon le contrat documenté dans [docs/INTEGRATION.md](./docs/INTEGRATION.md).
- **Couche Génération (`src/rag/`) :** applique le filtrage de pertinence, construit un prompt sécurisé contre les injections, appelle Gemini, valide les citations `[S1]`, `[S2]`, ... et déclenche l'abstention si nécessaire.
- **Couche Service (`api/`) :** coordonne le retriever et le pipeline RAG derrière `GET /health` et `POST /ask`.
- **Couche Présentation (`ui/`) :** interroge uniquement l'API FastAPI en HTTP, sans importer directement le modèle d'embeddings, ChromaDB ou le SDK Gemini.

Pour plus de détails sur la couche génération, consulter [docs/RAG_ARCHITECTURE.md](./docs/RAG_ARCHITECTURE.md).

## 7. Technologies utilisées

| Besoin | Technologie réelle |
|---|---|
| Langage | Python 3.12 |
| Extraction PDF et calcul numérique | PyMuPDF (`pymupdf`), NumPy |
| Embeddings | Sentence Transformers (`sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2`) |
| Base vectorielle | ChromaDB (persistant, espace `cosine`) |
| LLM et configuration | Google Gemini via le SDK officiel `google-genai`, `python-dotenv` |
| API backend | FastAPI, Uvicorn, Pydantic |
| Interface utilisateur | Streamlit, HTTPX |
| Tests automatisés | Pytest |

## 8. Évaluation

- **Évaluation des embeddings et du chunking (`python -m processing.benchmark --device cpu`) :** compare 2 modèles Sentence Transformers et 3 configurations (`300/50`, `500/100`, `800/150`) sur `data/evaluation/questions.json` avec Recall@5, MRR, temps d'encodage et débit, et génère `reports/embedding_benchmark.json` et `reports/embedding_comparison.md`.
- **Évaluation du retrieval ChromaDB (`python -m retrieval.evaluator --local-files-only --top-k 3`) :** mesure Recall@3, MRR et temps de recherche par langue sur la collection persistante `document_chunks`, et génère `reports/retrieval_evaluation.md`.
- **Calibration du seuil de pertinence (`RAG_MIN_RELEVANCE_SCORE`) :** les mesures de similarité cosinus effectuées sur les 10 questions annotées, des formulations naturelles du corpus et des questions hors corpus sont documentées dans [docs/RAG_ARCHITECTURE.md](./docs/RAG_ARCHITECTURE.md) et justifient la valeur par défaut `0.35`.
- **Validation logicielle (`pytest`) :** tests unitaires (loaders, chunking, vector store, indexeur, retriever, client Gemini mocké, citations, abstention, anti-injection, FastAPI et client HTTP Streamlit) et test d'intégration réel sur ChromaDB.

## 9. Structure du projet et fonctionnement des modules

```
Agent-de-recherche-documentaire/
├── api/                    # Service FastAPI (GET /health, POST /ask)
│   ├── main.py             # Endpoints et cycle de vie du pipeline RAG
│   └── schemas.py          # Contrats Pydantic requêtes/réponses
├── data/
│   ├── raw/demo/           # Corpus de démonstration (TXT, PDF, CSV)
│   ├── evaluation/         # Jeu de 10 questions annotées (questions.json)
│   └── processed/          # Documents et chunks générés localement (ignorés par Git)
├── docs/
│   ├── INTEGRATION.md      # Contrat d'intégration du module retrieval
│   └── RAG_ARCHITECTURE.md # Architecture Gemini, citations, API et UI
├── reports/                # Rapports d'évaluation et de sprints générés
├── src/
│   ├── ingestion/          # Point d'entrée CLI d'ingestion (run_ingestion.py)
│   ├── document_ingestion/ # Loaders multi-formats, nettoyage et pipeline JSONL
│   ├── processing/         # Chunking, embeddings et benchmark
│   ├── retrieval/          # Indexation ChromaDB, retriever, évaluateur et smoke test
│   └── rag/                # Configuration, client Gemini, prompt, citations et pipeline RAG
├── tests/                  # Suite de tests pytest (unitaires et intégration)
├── ui/                     # Interface Streamlit (client HTTP -> FastAPI)
│   ├── client.py           # Client HTTP httpx vers l'API
│   └── app.py              # Application web Streamlit
├── vector_db/              # Base ChromaDB générée localement (ignorée par Git)
├── .env.example            # Modèle de configuration (sans clé réelle)
├── pyproject.toml          # Dépendances et configuration du package
├── pytest.ini              # Configuration pytest
└── README.MD
```

### Détails des étapes données

- **Ingestion (`document_ingestion` / `ingestion`) :** sans argument, `python -m ingestion.run_ingestion` ingère `data/raw/demo/` et écrit `data/processed/documents.jsonl` (un objet JSON autonome par ligne). Des chemins de fichiers, dossiers ou URL HTTP(S) HTML explicites peuvent aussi être passés en argument ; aucun jeu de données distant n'est téléchargé automatiquement.
- **Chunking (`processing.chunker`) :** lit `data/processed/documents.jsonl` et écrit `data/processed/chunks.json` avec les identifiants, métadonnées de provenance et offsets de caractères.
- **Indexation (`retrieval.indexer`) :** charge `data/processed/chunks.json`, vérifie la compatibilité modèle/dimension, réutilise les vecteurs déjà indexés et stocke les nouveaux chunks dans `vector_db/`. Une réinitialisation requiert explicitement `--reset --confirm-reset`.

## 10. Installation, configuration et utilisation

### 1. Préparer l'environnement et installer les dépendances

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e ".[embeddings,retrieval,rag,api,ui,test]"
```

### 2. Configurer les variables d'environnement

Copier `.env.example` vers `.env` puis renseigner votre clé API Gemini :

```powershell
Copy-Item .env.example .env
# Éditer .env et définir GEMINI_API_KEY=...
```

> Ne jamais commiter le fichier `.env` (déjà exclu dans `.gitignore`).

### 3. Générer les données et l'index vectoriel ChromaDB

```powershell
.\.venv\Scripts\python.exe -m ingestion.run_ingestion
.\.venv\Scripts\python.exe -m processing.chunker --input data/processed/documents.jsonl --chunk-size 500 --overlap 100
.\.venv\Scripts\python.exe -m retrieval.indexer
```

Pour vérifier le retrieval indépendamment du LLM :

```powershell
.\.venv\Scripts\python.exe -m retrieval.smoke_test --local-files-only --query "Quels champs relient un chunk à sa source ?" --top-k 3
```

### 4. Lancer l'API FastAPI et l'interface Streamlit

Dans un **premier terminal** (backend FastAPI) :

```powershell
.\.venv\Scripts\python.exe -m uvicorn api.main:app --host 127.0.0.1 --port 8000
```

Dans un **second terminal** (interface Streamlit) :

```powershell
.\.venv\Scripts\python.exe -m streamlit run ui/app.py
```

### 5. Exécuter les tests automatisés

```powershell
# Tests unitaires (clients Gemini mockés, aucun quota consommé)
.\.venv\Scripts\python.exe -m pytest -v -m "not integration"

# Suite complète (inclut le test d'intégration ChromaDB + modèle local)
.\.venv\Scripts\python.exe -m pytest -v
```

## 11. Limites et points d'attention

- **Taille du corpus actuel :** l'application fonctionne actuellement sur un petit corpus de démonstration (9 documents, 22 chunks) et un jeu d'évaluation de 10 questions ; ces résultats valident le pipeline technique de bout en bout mais ne permettent pas d'extrapoler à un corpus académique massif.
- **Fichier ArXiv non exploité :** `data/arxiv-metadata-oai-snapshot.json` est présent dans le dépôt mais n'est ni lu ni supporté par les loaders actuels.
- **Vérification des citations :** le système garantit qu'une réponse informative cite au moins un passage réellement retourné par ChromaDB et supprime toute balise inventée, mais ne vérifie pas sémantiquement chaque affirmation au sein d'un passage.
- **Seuil et requêtes très courtes :** une requête d'un seul mot (par ex. `RAG?`) peut obtenir une similarité inférieure au seuil par défaut `0.35` ; il est conseillé de formuler une question complète ou d'ajuster le curseur de seuil dans l'interface.
- **Validation humaine :** la qualité des réponses dépend du découpage, du modèle d'embeddings et du modèle Gemini configuré ; une relecture humaine reste nécessaire pour tout usage professionnel.

## 12. Références

- Principe RAG : Lewis et al., *Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks* (2020)
- Contrat d'intégration du retrieval : [docs/INTEGRATION.md](./docs/INTEGRATION.md)
- Architecture génération, citations, API et UI : [docs/RAG_ARCHITECTURE.md](./docs/RAG_ARCHITECTURE.md)
