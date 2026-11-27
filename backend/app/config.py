from functools import lru_cache
from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_prefix="FEDMED_", extra="ignore")

    app_name: str = "FedMed-AI"
    version: str = "0.1.0"
    debug: bool = True
    log_level: str = "INFO"
    database_url: str = "sqlite:///./fedmed.db"
    artifacts_dir: Path = Path("./artifacts")
    datasets_dir: Path = Path("./backend/datasets")
    mlflow_tracking_uri: str = "sqlite:///./mlflow.db"

    seed: int = 42
    num_clients: int = 3
    rounds: int = 5
    local_epochs: int = 2
    batch_size: int = 32
    learning_rate: float = 0.001

    openrouter_api_key: str | None = Field(default=None, validation_alias="OPENROUTER_API_KEY")
    openrouter_base_url: str = Field(
        default="https://openrouter.ai/api/v1", validation_alias="OPENROUTER_BASE_URL"
    )
    llm_orchestrator_model: str | None = Field(
        default=None, validation_alias="LLM_ORCHESTRATOR_MODEL"
    )
    llm_data_quality_model: str | None = Field(
        default=None, validation_alias="LLM_DATA_QUALITY_MODEL"
    )
    llm_research_model: str | None = Field(default=None, validation_alias="LLM_RESEARCH_MODEL")
    llm_analyst_model: str | None = Field(default=None, validation_alias="LLM_ANALYST_MODEL")
    llm_risk_model: str | None = Field(default=None, validation_alias="LLM_RISK_MODEL")
    llm_decision_support_model: str | None = Field(
        default=None, validation_alias="LLM_DECISION_SUPPORT_MODEL"
    )
    llm_reviewer_model: str | None = Field(default=None, validation_alias="LLM_REVIEWER_MODEL")

    @property
    def llm_models(self) -> dict[str, str | None]:
        return {
            "orchestrator": self.llm_orchestrator_model,
            "data_quality": self.llm_data_quality_model,
            "research": self.llm_research_model,
            "analyst": self.llm_analyst_model,
            "risk": self.llm_risk_model,
            "decision_support": self.llm_decision_support_model,
            "reviewer": self.llm_reviewer_model,
        }


@lru_cache
def get_settings() -> Settings:
    return Settings()
