from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    app_name: str = "Chat with Docs"
    debug: bool = False

    gemini_api_key: str = ""
    embedding_model: str = "models/gemini-embedding-001"
    llm_model: str = "gemini-3.5-flash-lite"

    pinecone_api_key: str = ""
    pinecone_index: str = "chat-with-docs"
    pinecone_cloud: str = "aws"
    pinecone_region: str = "us-east-1"

    chunk_size: int = 1500
    chunk_overlap: int = 200
    embed_batch_size: int = 20
    max_history_tokens: int = 2000
    llm_temperature: float = 0.2
    rerank_model: str = "bge-reranker-v2-m3"
    rerank_fetch_multiplier: int = 3

    cors_origins: list[str] = [
        "http://localhost:5173",
        "http://127.0.0.1:5173",
    ]

    model_config = SettingsConfigDict(env_file=".env", extra="ignore")


settings = Settings()