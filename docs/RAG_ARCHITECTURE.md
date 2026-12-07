# Architecture RAG, génération Gemini et interface (Responsable 2)

Ce document décrit la couche de génération, l'API FastAPI et l'interface Streamlit
branchées sur le module `retrieval` de Responsable 1 ([INTEGRATION.md](./INTEGRATION.md)).

## 1. Séparation des couches

```
[ui/app.py (Streamlit)]
       │  HTTP (ui/client.py -> httpx)
       ▼
[api/main.py (FastAPI)]  ──► GET /health, POST /ask (api/schemas.py)
       │
       ▼
[src/rag/pipeline.py (RagPipeline)]
   ├──► retrieval.retriever.retrieve_documents()   [Responsable 1 / ChromaDB]
   ├──► rag.citations (seuil + alignement sources)
   ├──► rag.prompting (contexte [S1]..[Sk] + consigne d'abstention)
   └──► rag.llm_client.GeminiClient (google-genai)
```

- **`src/rag/config.py`** : charge la configuration depuis `.env` / variables d'environnement
  (`GEMINI_API_KEY`, `GEMINI_MODEL` par défaut `gemini-3.5-flash-lite`, `RAG_TOP_K`,
  `RAG_MIN_RELEVANCE_SCORE`, paramètres ChromaDB) avec validation numérique stricte et sans
  jamais exposer la clé API dans `repr()` ou les logs.
- **`src/rag/llm_client.py`** : encapsule le SDK officiel `google-genai` (`GeminiClient`) avec gestion
  explicite des erreurs de configuration (`LLMConfigurationError`), réseau (`LLMNetworkError`),
  API (`LLMApiError`) et réponses vides (`EmptyLLMResponseError`), en nettoyant tout secret éventuel
  dans les messages et chaînes d'exceptions.
- **`src/rag/prompting.py`** : formate les passages retrouvés sous forme de blocs `<document_excerpt>`
  balisés `[S1]`, `[S2]`, ... avec titre, source et section (sans transmettre le score cosinus brut
  à Gemini pour éviter toute confusion avec une probabilité), traite explicitement les extraits
  comme des données non fiables (protection anti prompt-injection) et impose de répondre uniquement
  à partir du contexte ou de retourner exactement `Je ne trouve pas cette information dans les documents fournis.`.
- **`src/rag/citations.py`** : rejette les scores non finis (`NaN`, `Infinity`), filtre les passages
  sous le seuil de pertinence, construit des citations traçables (`SourceCitation`) directement depuis
  les métadonnées ChromaDB, supprime toute balise inventée (ex. `[S99]`) et déclenche l'abstention
  si aucune citation valide n'appuie la réponse informative. Note : une citation valide assure la
  traçabilité vers le passage source mais ne garantit pas à elle seule la véracité factuelle.
- **`api/`** : expose `GET /health` et `POST /ask` avec validation Pydantic (`api/schemas.py`) et
  gestion propre du cycle de vie (`initialize_retriever` au démarrage, `close_retriever` à l'arrêt).
- **`ui/`** : interface Streamlit (`ui/app.py`) communiquant uniquement par HTTP via `ui/client.py`,
  sans import direct du modèle d'embeddings, de ChromaDB ni du SDK Gemini.

## 2. Justification du seuil de pertinence (`RAG_MIN_RELEVANCE_SCORE = 0.35`)

Le retriever retourne toujours `top_k` plus proches voisins, même pour une question hors corpus.
Pour calibrer `RAG_MIN_RELEVANCE_SCORE`, des mesures de similarité cosinus (`1 - distance`) ont été
réalisées directement sur la collection indexée `document_chunks` (`22` chunks, modèle
`sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2`, `top_k=3`) :

| Type de requête | Exemples mesurés | Plage de score top-1 |
|---|---|---:|
| 10 questions annotées (`data/evaluation/questions.json`, FR + EN) | *How are Recall@5 and MRR defined...*, *Comment calcule-t-on le MRR...* | **0.5177 – 0.7525** |
| Questions naturelles sur le corpus | *Quelle est la définition du RAG ?* (0.3705), *Quels champs relient un chunk à sa source ?* (0.3745), *Comment fonctionne le découpage en chunks ?* (0.5199) | **0.3705 – 0.5199** |
| Requête très courte (1 acronyme) | *RAG?* | **0.2433** |
| 6 questions hors corpus (FR + EN) | *Quelle est la capitale de la France ?* (0.0759), *quasar plasma therapy* (0.1516), *tarte aux pommes* (0.1821), *PostgreSQL replication* (0.3344) | **0.0759 – 0.3344** |

**Choix retenu : `0.35` par défaut** (configurable via `RAG_MIN_RELEVANCE_SCORE` et dans l'interface) :
- toutes les questions annotées (`>= 0.5177`) et les questions naturelles complètes sur le corpus (`>= 0.3705`) franchissent le seuil ;
- toutes les questions hors corpus testées (`<= 0.3344`) déclenchent immédiatement l'abstention sans appel inutile à Gemini ;
- pour les requêtes ambiguës qui dépasseraient `0.35`, les instructions système du prompt constituent une seconde barrière en imposant à Gemini de répondre `Je ne trouve pas cette information dans les documents fournis.`.
- Pour les requêtes ultra-courtes (ex. un seul mot comme `RAG?`), l'utilisateur peut abaisser le curseur dans la barre latérale ou formuler une question complète.
