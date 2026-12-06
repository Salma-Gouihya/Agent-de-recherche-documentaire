# Contrat d'intégration du retrieval

Le module de recherche est exposé sous le package `retrieval` (le dossier Python
est `src/retrieval/`). Il utilise la collection Chroma persistante
`document_chunks` dans `vector_db/` et le modèle
`sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2`, choisi au Sprint 2.
Le chargement du modèle est paresseux : il n'a lieu qu'à la première recherche
non vide.

## Préparation et initialisation

Installer les extras nécessaires et indexer le corpus traité :

```powershell
python -m pip install -e ".[retrieval,embeddings]"
python -m retrieval.indexer
```

Le script indexeur vérifie les chunks et la compatibilité modèle/dimension,
traite les chunks par lots, conserve les vecteurs déjà présents et écrit dans
`vector_db/`. Il ne réinitialise pas la collection sans les options explicites
`--reset --confirm-reset`.

Le point d'entrée de recherche ouvre uniquement une base et une collection déjà
indexées. Il ne crée pas une collection vide si elles sont absentes; l'erreur
demande de lancer l'indexeur.

Initialiser ensuite le retriever dans le processus qui effectuera les appels :

```python
from retrieval.retriever import initialize_retriever, retrieve_documents

initialize_retriever(
    db_path="vector_db",
    collection_name="document_chunks",
    model_name="sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
    device="cpu",
)

results = retrieve_documents(
    query="Quelle est la définition du RAG ?",
    top_k=3,
)

for result in results:
    print(result["text"])
    print(result["source"])
    print(result["section"])
    print(result["score"])
```

`initialize_retriever()` accepte `db_path`, `collection_name`, `model_name`,
`device`, `cache_folder` et `local_files_only`. Le défaut matériel est `cpu`;
la même valeur de `model_name` que celle de l'indexeur est obligatoire. Cette
fonction ouvre la collection existante mais ne l'indexe pas.
Pour charger et valider le modèle avant le premier appel (par exemple hors
mesure de latence), l'objet retourné expose aussi `warm_up()`.

## Contrat de `retrieve_documents`

La signature publique est `retrieve_documents(query: str, top_k: int = 3)`.
`query` doit être une chaîne non vide et `top_k` un entier strictement positif.
Une collection vide renvoie `[]`. Les résultats sont triés par pertinence et
ont cette forme :

```python
[
    {
        "chunk_id": "chunk_001",
        "document_id": "doc_001",
        "text": "Contenu du passage...",
        "title": "Titre du document",
        "source": "source.pdf",
        "section": "Introduction",
        "chunk_index": 0,
        "score": 0.85,
    }
]
```

`score` est la similarité cosinus `1 - distance` renvoyée par Chroma configuré
avec l'espace `cosine`. Il s'agit d'une transformation affine de cette distance,
pas d'une probabilité de pertinence, ni d'une mesure de confiance du LLM.
`section` vaut `None` lorsqu'aucune section n'est renseignée.

## Erreurs et fermeture

- `EmptyQueryError` (sous-classe de `ValueError`) : question absente ou blanche.
- `RetrievalConfigurationError` : retriever non initialisé ou base/collection
  persistante absente.
- `EmbeddingCompatibilityError` : modèle, dimension ou configuration vectorielle
  incompatibles.
- `VectorStoreError` : erreur d'ouverture, d'accès ou de requête ChromaDB.
- `EmbeddingError` : modèle d'embeddings indisponible ou échec de génération.
- `RetrievalError` : autre échec explicite pendant la recherche sémantique.

Les erreurs ne sont pas transformées en résultats vides. Une collection sans
résultat renvoie une liste vide, mais une erreur de stockage ou de modèle est
levée explicitement. Fermer le client à la fin du processus avec :

```python
from retrieval.retriever import close_retriever

close_retriever()
```

## Test indépendant du LLM

Depuis la racine du dépôt, exécuter une recherche réelle et afficher les
passages avec leur provenance, sans instancier le LLM de Salma ni l'interface :

```powershell
python -m retrieval.smoke_test --local-files-only
python -m retrieval.smoke_test --query "Quels champs relient un chunk à sa source ?" --top-k 3
```

Le script échoue explicitement si la base, la collection ou le modèle requis
n'est pas disponible; il retourne du JSON sur stdout et ne génère aucune réponse.
