from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    anthropic_api_key: str = ""
    judge_model: str = "claude-sonnet-4-6"
    judge_temperature: float = 0.0
    concurrency: int = 5
    max_retries: int = 3
    retry_base_delay: float = 1.0
    max_claims_per_answer: int = 12
    relevancy_questions: int = 3
    max_judge_tokens: int = 512

    model_config = {"env_file": ".env", "extra": "ignore"}


settings = Settings()
