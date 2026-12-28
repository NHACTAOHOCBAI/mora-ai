import os
from typing import Optional
from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

class Settings(BaseSettings):
    # Provider configuration is populated from the Admin control plane.
    openai_api_key: str | None = Field(default=None, validation_alias="MORA_RUNTIME_OPENAI_KEY")
    openai_model: str | None = Field(default=None, validation_alias="MORA_RUNTIME_CHAT_MODEL")
    openai_parser_model: str | None = Field(default=None, validation_alias="MORA_RUNTIME_PARSER_MODEL")
    openai_embedding_model: str | None = Field(default=None, validation_alias="MORA_RUNTIME_EMBEDDING_MODEL")
    openai_timeout: float = 60.0
    openai_max_retries: int = 2
    pdf_page_timeout_seconds: float = Field(default=45, gt=0, allow_inf_nan=False)
    pdf_parse_timeout_seconds: float = Field(default=1200, gt=0, allow_inf_nan=False)
    backend_url: str = "http://localhost:8080"
    ai_service_internal_key: Optional[str] = None
    chat_request_timeout_seconds: float = Field(default=75, gt=0, allow_inf_nan=False)
    chat_page_fetch_timeout: float = 20.0
    chat_log_include_content: bool = False
    eval_space_id: int | None = None
    eval_capture_dir: str | None = None
    eval_otlp_endpoint: str | None = None
    runtime_model_prices: dict[str, dict[str, float]] = Field(default_factory=dict, exclude=True)
    retrieval_enabled: bool = False

    # Qdrant Vector Database
    qdrant_url: Optional[str] = None
    qdrant_host: str = "localhost"
    qdrant_port: int = 6333
    qdrant_api_key: Optional[str] = None

    # Retrieval & Embedding
    retrieval_top_k: int = 5
    retrieval_dense_limit: int = 20
    retrieval_sparse_limit: int = 20

    # Operational analytics. Rates are USD per million tokens and are deliberately
    # configuration, rather than hard-coded provider pricing.
    ai_usage_vnd_per_usd: float | None = Field(default=None, validation_alias="MORA_RUNTIME_VND_PER_USD")
    ai_usage_pricing_version: str | None = Field(default=None, validation_alias="MORA_RUNTIME_PRICING_VERSION")

    def model_prices(self):
        return self.runtime_model_prices

    # Credentials belong to the AI service, independent of process cwd.
    model_config = SettingsConfigDict(
        env_file=os.path.join(os.path.dirname(__file__), "..", "..", ".env"),
        env_file_encoding="utf-8",
        extra="ignore"
    )

settings = Settings()
