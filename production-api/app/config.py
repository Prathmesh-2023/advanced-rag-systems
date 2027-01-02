"""
Centralized Configuration
Uses pydantic-settings for validated environment variable
"""

from pydantic_settings import BaseSettings
from pydantic import SecretStr
from functools import lru_cache
from dotenv import load_dotenv

load_dotenv()


class Settings(BaseSettings):

    # LLM Configuration
    groq_api_key: SecretStr
    primary_model: str = "openai/gpt-oss-120b"
    fallback_model: str = "openai/gpt-oss-20b"

    # LangSmith
    langchain_tracing_v2: bool = True
    langsmith_api_key: SecretStr = SecretStr("")
    langsmith_project: str = "production-api"

    # Application
    app_env: str = "development"
    log_level: str = "INFO"
    rate_limit: str = "20/minute"
    cache_ttl_seconds: int = 300
    max_retries: int = 3

    model_config = {"env_file": ".env", "extra": "ignore"}

    @property
    def is_production(self) -> bool:
        return self.app_env == "production"


@lru_cache
def get_settings() -> Settings:
    """Cached settings instance - loaded once, reused everywhere."""
    return Settings()  # type: ignore
