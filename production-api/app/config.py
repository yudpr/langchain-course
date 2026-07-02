from functools import lru_cache

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Application settings loaded from .env (or environment variables).

    The PROD_API_* vars override the global LANGSMITH_* values so this
    project can run with tracing enabled while the course demos keep it
    disabled — all from the same .env file.
    """

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # -- LLM (features: error handling + retries) --
    openai_api_key: str
    primary_model: str = "gpt-4o-mini"
    fallback_model: str = "gpt-4o-mini"
    temperature: float = 0.0
    max_retries: int = 3

    # -- LangSmith (feature: tracing) --
    # api_key + endpoint use the standard env vars (shared across projects).
    # tracing + project use PROD_API_* aliases to override the global
    # LANGSMITH_* defaults that are set to false / "rag-learning" for the
    # course demos in the same .env file.
    langsmith_tracing: bool = Field(
        default=True,
        validation_alias="PROD_API_LANGSMITH_TRACING",
    )
    langsmith_api_key: str = ""
    langsmith_project: str = Field(
        default="production-api",
        validation_alias="PROD_API_LANGSMITH_PROJECT",
    )
    langsmith_endpoint: str = "https://api.smith.langchain.com"

    # -- Application --
    app_env: str = "development"
    log_level: str = "INFO"
    rate_limit: str = "20/minute"
    cache_ttl_seconds: int = 300
    max_tokens_per_request: int = 4000

    @property
    def is_production(self) -> bool:
        return self.app_env == "production"

    def apply_langsmith_env(self) -> None:
        """Push LangSmith settings into os.environ before LangChain imports.

        Must be called early in app startup (before any langchain import)
        so the SDK picks up the correct tracing config.  Without this the
        global LANGSMITH_TRACING=false from .env would disable tracing even
        though this project's config enables it.
        """
        import os

        os.environ["LANGSMITH_TRACING"] = (
            "true" if self.langsmith_tracing else "false"
        )
        if self.langsmith_api_key:
            os.environ["LANGSMITH_API_KEY"] = self.langsmith_api_key
        if self.langsmith_project:
            os.environ["LANGSMITH_PROJECT"] = self.langsmith_project
        if self.langsmith_endpoint:
            os.environ["LANGSMITH_ENDPOINT"] = self.langsmith_endpoint


@lru_cache
def get_settings() -> Settings:
    """Cached settings instance — loads .env once, reused everywhere."""
    return Settings()
