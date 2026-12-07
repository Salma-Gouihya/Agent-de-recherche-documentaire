"""HTTP client used by the Streamlit UI to communicate with the FastAPI service."""

import os
from typing import Any

import httpx

DEFAULT_API_BASE_URL = "http://127.0.0.1:8000"


class ApiClientError(RuntimeError):
    """Raised when the FastAPI RAG service cannot be reached or returns an error."""

    def __init__(self, message: str, *, status_code: int | None = None) -> None:
        super().__init__(message)
        self.status_code = status_code


class RagApiClient:
    """Thin HTTP client wrapping GET /health and POST /ask."""

    def __init__(
        self,
        base_url: str | None = None,
        *,
        timeout: float = 30.0,
        http_client: httpx.Client | None = None,
    ) -> None:
        resolved = (
            base_url
            if base_url is not None
            else os.getenv("API_BASE_URL", DEFAULT_API_BASE_URL)
        )
        cleaned = resolved.strip().rstrip("/")
        if not cleaned:
            raise ValueError("base_url must not be empty")
        self.base_url = cleaned
        self.timeout = timeout
        self._external_client = http_client

    def _request(self, method: str, path: str, *, json_body: dict[str, Any] | None = None) -> dict[str, Any]:
        url = f"{self.base_url}{path}" if self._external_client is None else path
        try:
            if self._external_client is not None:
                response = self._external_client.request(
                    method, url, json=json_body, timeout=self.timeout
                )
            else:
                with httpx.Client(timeout=self.timeout) as client:
                    response = client.request(method, url, json=json_body)
        except httpx.TimeoutException as exc:
            raise ApiClientError(
                "Le serveur API met trop de temps à répondre. Veuillez réessayer."
            ) from exc
        except httpx.ConnectError as exc:
            raise ApiClientError(
                f"Impossible de joindre l'API à l'adresse {self.base_url}. "
                "Vérifiez que FastAPI est démarré."
            ) from exc
        except httpx.HTTPError as exc:
            raise ApiClientError(f"Erreur réseau lors de l'appel à l'API : {exc}") from exc

        if response.status_code >= 400:
            detail = self._extract_error_detail(response)
            raise ApiClientError(detail, status_code=response.status_code)

        try:
            payload = response.json()
        except ValueError as exc:
            raise ApiClientError("Réponse JSON invalide reçue de l'API.") from exc

        if not isinstance(payload, dict):
            raise ApiClientError("Format de réponse inattendu reçu de l'API.")
        return payload

    @staticmethod
    def _extract_error_detail(response: httpx.Response) -> str:
        try:
            data = response.json()
        except ValueError:
            return f"Erreur API (HTTP {response.status_code})."
        if isinstance(data, dict) and "detail" in data:
            detail = data["detail"]
            if isinstance(detail, str):
                return detail
            return f"Requête invalide (HTTP {response.status_code}) : {detail}"
        return f"Erreur API (HTTP {response.status_code})."

    def health(self) -> dict[str, Any]:
        """Call GET /health on the FastAPI service."""
        return self._request("GET", "/health")

    def ask(
        self,
        question: str,
        *,
        top_k: int = 3,
        min_relevance_score: float | None = None,
    ) -> dict[str, Any]:
        """Submit a question to POST /ask and return the parsed JSON response."""
        if not isinstance(question, str) or not question.strip():
            raise ValueError("La question ne peut pas être vide.")
        body: dict[str, Any] = {
            "question": question.strip(),
            "top_k": top_k,
        }
        if min_relevance_score is not None:
            body["min_relevance_score"] = min_relevance_score
        return self._request("POST", "/ask", json_body=body)
