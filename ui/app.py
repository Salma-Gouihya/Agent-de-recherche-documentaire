"""Streamlit interface for the N1 RAG document research agent."""

import os

import streamlit as st

from ui.client import ApiClientError, DEFAULT_API_BASE_URL, RagApiClient


def main() -> None:
    st.set_page_config(
        page_title="Agent de recherche documentaire (RAG)",
        page_icon="📚",
        layout="wide",
    )

    st.title("Agent de recherche documentaire (RAG)")
    st.caption(
        "Posez une question en langage naturel sur le corpus scientifique. "
        "Les réponses s'appuient uniquement sur les passages retrouvés et leurs sources."
    )

    with st.sidebar:
        st.header("Paramètres")
        default_url = os.getenv("API_BASE_URL", DEFAULT_API_BASE_URL)
        api_url = st.text_input("URL de l'API FastAPI", value=default_url)
        top_k = st.slider("Nombre de passages (top_k)", min_value=1, max_value=10, value=3)
        min_relevance_score = st.slider(
            "Seuil minimal de pertinence",
            min_value=0.0,
            max_value=1.0,
            value=0.35,
            step=0.05,
        )

        client = RagApiClient(base_url=api_url)
        st.divider()
        st.subheader("État du service")
        try:
            health = client.health()
            if health.get("status") == "ok":
                st.success("API prête")
            else:
                st.warning(f"API dégradée : {health.get('detail') or 'vérifiez la configuration'}")
            st.caption(
                f"Modèle LLM : `{health.get('model', 'inconnu')}`\n\n"
                f"Collection : `{health.get('collection_name', 'inconnue')}`"
            )
        except (ApiClientError, ValueError) as exc:
            st.error(str(exc))

    with st.form(key="rag_question_form"):
        question = st.text_area(
            "Votre question",
            placeholder="Ex. : Quels sont les rôles du retriever et du générateur dans un pipeline RAG ?",
            height=100,
        )
        submitted = st.form_submit_button("Rechercher et répondre", type="primary")

    if not submitted:
        return

    if not question.strip():
        st.warning("Veuillez saisir une question avant de lancer la recherche.")
        return

    with st.spinner("Recherche des passages et génération de la réponse..."):
        try:
            result = client.ask(
                question,
                top_k=top_k,
                min_relevance_score=min_relevance_score,
            )
        except (ApiClientError, ValueError) as exc:
            st.error(f"Impossible d'obtenir une réponse : {exc}")
            return

    st.subheader("Réponse")
    if result.get("abstained"):
        st.warning(result.get("answer", "Je ne trouve pas cette information dans les documents fournis."))
        if result.get("max_score") is not None:
            st.caption(
                f"Score maximal observé : {result['max_score']:.4f} "
                f"(seuil requis : {result.get('min_relevance_score', min_relevance_score):.2f})"
            )
    else:
        st.markdown(result.get("answer", ""))

    sources = result.get("sources") or []
    st.subheader("Sources et extraits utilisés")
    if not sources:
        st.info("Aucune source citée pour cette réponse.")
        return

    for item in sources:
        section_label = item.get("section") or "Section non spécifiée"
        cited_badge = " · Citée" if item.get("cited") else ""
        header = (
            f"[{item.get('source_id', '?')}] {item.get('title', 'Sans titre')} "
            f"— {item.get('source_name', item.get('source', ''))} "
            f"({section_label}, score {float(item.get('score', 0.0)):.4f}{cited_badge})"
        )
        with st.expander(header, expanded=True):
            st.write(item.get("excerpt", ""))
            st.caption(
                f"Document ID : `{item.get('document_id', '')}` · "
                f"Chunk ID : `{item.get('chunk_id', '')}` · "
                f"Index : `{item.get('chunk_index', '')}`"
            )


if __name__ == "__main__":
    main()
