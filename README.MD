# Agent de recherche documentaire

> Agent IA capable de répondre en langage naturel à des questions sur un corpus d'articles scientifiques, en citant ses sources (architecture RAG).



## 1. Contexte

Les chercheurs, étudiants et ingénieurs doivent consulter un grand nombre de documents (articles, PDF, rapports) pour trouver une information précise. Cette recherche manuelle est longue et fastidieuse.

Les grands modèles de langage (LLM) savent répondre à des questions en langage naturel, mais ils ne connaissent pas les documents propres à l'utilisateur et peuvent **inventer des réponses** (hallucinations). L'approche **RAG** (*Retrieval-Augmented Generation*) répond à ce problème : l'agent va d'abord chercher les passages pertinents dans les documents, puis le LLM rédige sa réponse **à partir de ces passages uniquement**.

## 2. Problématique

> Comment permettre à un utilisateur d'interroger en langage naturel un ensemble de documents scientifiques et d'obtenir des réponses **fiables, précises et sourcées**, tout en limitant les hallucinations du LLM ?

Questions techniques sous-jacentes :
- Comment découper les documents pour que les passages retrouvés soient pertinents ?
- Quel modèle d'embeddings choisir pour représenter le texte ?
- Comment vérifier que les citations affichées correspondent bien à la réponse ?

## 3. Dataset

- **Nom :** Natural Language Processing Research Papers
- **Source :** Kaggle (auteur : subhamjain)
- **Contenu :** articles scientifiques du domaine du traitement automatique du langage (NLP)

| Colonne | Description |
|---|---|
| `article` | Texte complet de l'article |
| `abstract` | Résumé de l'article |
| `section_names` | Noms des sections de l'article |

**Utilisation dans le projet :**
- `article` : source de connaissances de l'agent (découpage en passages puis vectorisation) ;
- `section_names` : enrichissement des citations (indiquer de quelle section provient une réponse) ;
- `abstract` : référence pour vérifier la qualité des réponses.

> Le dataset complet est versionné avec Git LFS, car il dépasse la limite de taille de GitHub pour les fichiers Git classiques. Git LFS doit être installé pour cloner et récupérer le contenu du fichier.

## 4. Objectifs

**Objectif général :** concevoir un agent de recherche documentaire fonctionnel basé sur une architecture RAG.

**Objectifs spécifiques :**
1. Ingérer et nettoyer le corpus d'articles.
2. Découper les textes en passages et les convertir en vecteurs (embeddings).
3. Stocker les vecteurs dans une base vectorielle.
4. Retrouver les passages les plus proches d'une question.
5. Générer une réponse appuyée sur ces passages, avec **références aux sources**.
6. Évaluer la pertinence des réponses et des citations.
7. Proposer une interface simple pour la démonstration.

## 5. Fonctionnalités prévues

- Recherche en langage naturel dans le corpus d'articles
- Réponses rédigées par un LLM à partir des extraits retrouvés
- Citation des sources (titre ou identifiant de l'article, section, passage utilisé)
- Résumé des documents trouvés
- Indication claire quand l'information n'est pas présente dans le corpus
- Interface web simple pour poser des questions (Streamlit ou Gradio)

**Évolutions possibles (si le temps le permet) :**
- Historique de conversation (questions de suivi)
- Ajout de nouveaux documents PDF par l'utilisateur
- Filtrage par thème ou par section

## 6. Architecture

```
Documents ──► Nettoyage ──► Découpage ──► Embeddings ──► Base vectorielle
                                                              │
Question ──► Embedding de la question ──► Recherche (top-k) ◄─┘
                                              │
                                  Passages pertinents + question
                                              │
                                              ▼
                                   LLM ──► Réponse + sources
```

## 7. Technologies

| Besoin | Outil envisagé |
|---|---|
| Langage | Python |
| Orchestration RAG | LangChain ou LlamaIndex |
| Embeddings | sentence-transformers (ou API d'embeddings) |
| Base vectorielle | ChromaDB ou FAISS |
| LLM | Claude (API) ou autre LLM |
| Manipulation des données | pandas |
| Interface | Streamlit ou Gradio |

## 8. Évaluation

- **Pertinence de la recherche :** les passages retrouvés contiennent-ils la réponse ?
- **Fidélité de la réponse :** la réponse est-elle bien appuyée sur les passages cités ?
- **Qualité des citations :** la source affichée correspond-elle au contenu utilisé ?
- **Comparaison avec une référence :** utilisation des résumés (`abstract`) comme base de vérification.
- **Réglages testés :** taille des passages, nombre de passages retrouvés (top-k), choix du modèle d'embeddings.



## 10. Structure du projet

```
Agent-recherche-documentaire/
├── data/
│   ├── raw/            # Documents source pris en charge (à fournir)
│   └── processed/      # Documents nettoyés en JSONL (générés)
├── notebooks/          # Exploration et tests
├── src/
│   ├── ingestion/          # Commande reproductible d'ingestion
│   ├── document_ingestion/ # Ingestion et nettoyage du corpus
│   └── processing/         # Chunking et évaluation des embeddings
├── reports/                # Rapports d'évaluation générés
├── tests/              # Tests pytest
├── app.py              # Interface (Streamlit/Gradio)
├── requirements.txt    # Dépendances Python
└── README.md
```

### Ingestion et préparation du corpus

Les loaders acceptent les fichiers PDF (PyMuPDF), TXT, CSV, HTML locaux et les
pages HTML accessibles en HTTP(S). Les CSV doivent contenir une colonne parmi
`content`, `article`, `text` ou `abstract`. Les autres colonnes sont conservées
dans les métadonnées. Le PDF est représenté par une entrée par page; les autres
formats produisent une entrée par fichier/ligne CSV. Les doublons de contenu
sont retirés et leurs sources alternatives sont conservées dans
`metadata.duplicate_sources`.

```bash
pip install -e ".[test]"
python -m ingestion.run_ingestion
python -m pytest
```

Sans argument, la commande ingère le corpus de démonstration de
`data/raw/demo/`; des chemins de fichiers ou dossiers compatibles peuvent aussi
être fournis. Le pipeline crée `data/processed/documents.jsonl` et chaque ligne
est un document JSON autonome.

Le dossier `data/processed/` est une sortie générée; aucun dataset distant n'est
téléchargé par l'ingestion. Les URL HTML ne sont récupérées que lorsqu'elles
sont explicitement fournies. Le fichier JSON ArXiv déjà présent dans `data/`
n'est pas un format pris en charge par cette étape et n'est pas lu par défaut.
Le dossier `data/raw/demo/` contient des documents originaux de démonstration;
ils ne proviennent pas du dataset Kaggle.

### Chunking et comparaison des embeddings

Le chunker lit le JSONL du sprint 1 et conserve la provenance des documents.
Il préfère les fins de paragraphes, de phrases puis de mots, tout en respectant
la taille maximale et le chevauchement configurés.

```bash
# Produire un fichier chunks.json avec une configuration individuelle
python -m processing.chunker --input data/processed/documents.jsonl --chunk-size 500 --overlap 100

# Installer les modèles uniquement pour exécuter l'évaluation
pip install -e ".[embeddings,test]"
```

La comparaison complète des trois tailles (300/50, 500/100, 800/150) et des
deux modèles exige un corpus JSONL et un jeu d'évaluation annoté. Créer
`data/evaluation/questions.json` comme liste de questions avec, pour chacune,
les identifiants de documents pertinents :

```json
[
  {
    "question": "Question vérifiée par rapport au corpus",
    "language": "fr",
    "relevant_document_ids": ["identifiant-document"]
  }
]
```

Les identifiants doivent être jugés à partir du corpus réel. Le champ
`language` est recommandé (code ISO, par exemple `en` ou `fr`) : les scores
par langue permettront de comparer la compatibilité observée au-delà des
descriptions générales des modèles. Le benchmark ne fabrique ni documents ni
résultats. Puis lancer :

```bash
python -m processing.benchmark --device cpu
```

Les vecteurs sont normalisés et mesurés avec Recall@5, MRR, temps d'encodage et
dimension. Un modèle est chargé une fois par exécution et le cache standard de
Sentence Transformers est réutilisé. Le modèle et la configuration ayant le
meilleur Recall@k (puis MRR, puis débit en cas d'égalité) sont inscrits dans
`reports/embedding_benchmark.json` et `reports/embedding_comparison.md`; leurs
chunks sont enregistrés dans `data/processed/chunks.json`.
`--local-files-only` désactive tout téléchargement de modèle si seuls les
modèles déjà en cache doivent être utilisés.

## 11. Installation et utilisation

```bash
# Cloner le dépôt
git clone https://github.com/Salma-Gouihya/Agent-de-recherche-documentaire.git
cd Agent-de-recherche-documentaire

# Installer les dépendances
pip install -r requirements.txt

# Lancer l'application
streamlit run app.py
```

_Ces commandes seront ajustées au fur et à mesure de l'avancement du projet._


## 13. Limites et points d'attention

- La qualité des réponses dépend directement de la qualité du découpage et des embeddings.
- L'agent ne peut répondre qu'à partir des documents du corpus.
- Une validation humaine reste nécessaire pour un usage professionnel.

## 14. Références

- Dataset : *Natural Language Processing Research Papers*, Kaggle
- Principe RAG : Lewis et al., *Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks* (2020)
