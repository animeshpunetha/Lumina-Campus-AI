import os
from langchain_core.embeddings import Embeddings
from langchain_openai import OpenAIEmbeddings

from app.config import settings


def get_embeddings_model(provider: str | None = None) -> Embeddings:
    """
    Factory to retrieve the appropriate embedding model based on provider.
    Currently supports: 'huggingface' (BAAI/bge-small-en-v1.5) and 'openai'.
    """
    if provider is None:
        provider = getattr(settings, "embedding_provider", "huggingface")

    provider = provider.lower().strip()

    if provider == "openai":
        return OpenAIEmbeddings(
            model=settings.openai_embedding_model,
            api_key=settings.openai_api_key,
        )
    elif provider == "huggingface":
        from langchain_huggingface import HuggingFaceEmbeddings
        model_name = "BAAI/bge-small-en-v1.5"
        model_kwargs = {"device": "cpu"}
        encode_kwargs = {"normalize_embeddings": True}
        return HuggingFaceEmbeddings(
            model_name=model_name,
            model_kwargs=model_kwargs,
            encode_kwargs=encode_kwargs,
        )
    else:
        raise ValueError(f"Unknown embedding provider: {provider}")
