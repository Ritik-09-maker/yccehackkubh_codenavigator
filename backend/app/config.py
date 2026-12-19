from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Runtime settings for the MED-04 landmark extraction service."""

    host: str = "127.0.0.1"
    port: int = 8000
    allowed_origins: str = (
        "http://localhost:5173,http://127.0.0.1:5173,"
        "http://localhost:4173,http://127.0.0.1:4173"
    )
    min_detection_confidence: float = 0.35
    min_tracking_confidence: float = 0.35
    min_handedness_confidence: float = 0.60
    assume_unmirrored_input: bool = True
    enable_hands_fallback: bool = True
    max_frame_bytes: int = 2_000_000

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    @property
    def cors_origins(self) -> list[str]:
        return [
            origin.strip()
            for origin in self.allowed_origins.split(",")
            if origin.strip()
        ]


settings = Settings()
