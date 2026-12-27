from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Optional

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # Server
    APP_ENV: str = "production"
    APP_HOST: str = "0.0.0.0"
    APP_PORT: int = 8000
    LOG_LEVEL: str = "INFO"
    DATA_RESIDENCY_REGION: str = "ap-south-1"

    # Database
    DATABASE_URL: str = "sqlite:///./data/starr_copilot.db"

    # Eval Hook (exact contract required by automated grader)
    EVAL_HOOK_ENABLED: bool = True

    # Legacy SOAP Core Service (M6)
    SOAP_ENDPOINT_URL: str = "https://d1zpa9eaxy19y4.cloudfront.net/core"
    SOAP_NAMESPACE: str = "http://starrhealth.example/core/v1"
    SOAP_USERNAME: str = "sandbox"
    SOAP_PASSWORD: str = "starr-sandbox"
    SOAP_TIMEOUT_SECONDS: int = 20
    SOAP_MAX_RETRIES: int = 4
    SOAP_SESSION_MAX_AGE_SECONDS: int = 270  # Refresh before 5-min expiry
    SOAP_SESSION_MAX_CALLS: int = 22         # Refresh before 25-call expiry
    SOAP_ENABLED: bool = True

    # OCR & LLM
    OCR_PROVIDER: str = "auto"  # "auto" | "gemini" | "local"
    GEMINI_API_KEY: Optional[str] = None
    GEMINI_MODEL: str = "gemini-2.5-flash"
    GEMINI_INDIA_VERTEX_ENDPOINT: Optional[str] = None
    USE_LOCAL_OCR_FALLBACK: bool = True
    GEMINI_ALWAYS_FOR_HANDWRITING: bool = True

    # Async Queue Worker
    WORKER_CONCURRENCY: int = 4
    JOB_MAX_RETRIES: int = 3
    JOB_RETRY_BASE_SECONDS: float = 1.5

    # Storage & Policy Config
    STORAGE_DIR: str = "./data/storage"
    MAX_UPLOAD_MB: int = 50
    POLICY_RULES_PATH: str = "./config/policy_rules.yaml"
    POLICY_CLAUSES_PATH: str = "./config/policy_clauses.json"

    # Cost accounting (INR)
    USD_TO_INR: float = 85.0
    GEMINI_INPUT_USD_PER_1M: float = 0.30
    GEMINI_OUTPUT_USD_PER_1M: float = 2.50

    # Adjudication
    APPROVE_DEDUCTION_TOLERANCE_RATIO: float = 0.05
    REFERENCE_DATE: Optional[str] = None

    @property
    def storage_path(self) -> Path:
        p = Path(self.STORAGE_DIR)
        p.mkdir(parents=True, exist_ok=True)
        return p

    @property
    def gemini_enabled(self) -> bool:
        return bool(self.GEMINI_API_KEY and self.GEMINI_API_KEY.strip()) and self.OCR_PROVIDER in ("auto", "gemini")

    def estimate_cost_inr(self, input_tokens: int, output_tokens: int) -> float:
        usd = (input_tokens / 1_000_000) * self.GEMINI_INPUT_USD_PER_1M + (
            output_tokens / 1_000_000
        ) * self.GEMINI_OUTPUT_USD_PER_1M
        return round(usd * self.USD_TO_INR, 4)


@lru_cache
def get_settings() -> Settings:
    return Settings()
