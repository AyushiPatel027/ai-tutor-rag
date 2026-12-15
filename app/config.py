from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    app_name: str = "AI Tutor Microservice"
    database_url: str = "postgresql+asyncpg://ai_tutor:ai_tutor@localhost:5432/ai_tutor"

    # Must match backend-school's JWT_ACCESS_SECRET (src/middlewares/auth.js) — that
    # backend signs access tokens HS256 with only {sub, email, role, schoolId, branchId},
    # so class/subject are NOT in the token and must come from the request instead.
    jwt_access_secret: str = "change-me"
    jwt_algorithm: str = "HS256"

    llm_provider: str = "ollama"  # ollama | openai | anthropic
    ollama_base_url: str = "http://localhost:11434"
    ollama_model: str = "llama3.1"
    openai_api_key: str | None = None
    openai_model: str = "gpt-4o-mini"
    anthropic_api_key: str | None = None
    anthropic_model: str = "claude-sonnet-4-5"

    embeddings_provider: str = "sentence_transformers"  # sentence_transformers | openai | voyage
    embedding_dim: int = 384
    # Multilingual on purpose: on Gujarati study questions the old default (all-MiniLM-L6-v2, an
    # English-only model) found the right chapter first 10% of the time vs 93% for this one
    # (scripts/benchmark_embeddings.py, 2026-10-02, 29 hand-written questions, one standard).
    # Same 384 dimensions, so no schema change -- but vectors from the two models are not
    # comparable: anything ingested with the old model must be re-ingested.
    sentence_transformers_model: str = "intfloat/multilingual-e5-small"
    # e5-style models need "query: " / "passage: " prefixes; None = auto (see
    # providers/embeddings/sentence_transformers_provider.resolve_prefixes).
    sentence_transformers_query_prefix: str | None = None
    sentence_transformers_passage_prefix: str | None = None
    openai_embedding_model: str = "text-embedding-3-small"
    voyage_api_key: str | None = None
    voyage_model: str = "voyage-3"

    stt_provider: str = "faster_whisper"  # faster_whisper | openai
    faster_whisper_model: str = "base"

    tts_provider: str = "edge_tts"  # edge_tts | openai
    edge_tts_voice: str = "en-US-AriaNeural"
    openai_tts_model: str = "tts-1"
    openai_tts_voice: str = "alloy"
    # /voice limits: the largest recording accepted, and how much of an answer is read aloud (the text stays complete).
    voice_max_audio_bytes: int = 20 * 1024 * 1024
    voice_max_spoken_chars: int = 1500

    # Where records-based tools (weak subjects, progress, reminders) read marks/attendance/
    # timetable from: none | fake | sql. Default none -- see app/records/factory.py.
    records_backend: str = "none"
    # Reminder times are computed in the school's local time.
    school_timezone: str = "Asia/Kolkata"

    # Tenant that owns the shared curriculum library (official textbooks etc.), loaded once for
    # every school. Retrieval searches the caller's own school AND this tenant. Set to an empty
    # string to disable sharing. Tokens carrying this school id are rejected (api/deps.py).
    library_school_id: str = "__library__"

    # Demo/testing only: never reuse or store cached tutor answers, so every question calls the LLM
    # (and the agent's tool-calling loop). Off in production.
    disable_answer_cache: bool = False

    # Record every OpenAI call's tokens and estimated cost per feature (ai_tutor.usage_log). See app/services/usage.py.
    usage_logging: bool = True

    retrieval_top_k: int = 5
    # Cosine-distance cutoff for retrieved chunks (smaller = closer). None disables it. Left
    # off until it has been calibrated on the real library -- a guessed value would silently
    # hide good chunks. Calibrate with scripts/try_retrieval.py on known questions first.
    retrieval_max_distance: float | None = None
    chunk_size: int = 800
    chunk_overlap: int = 100

    # Storage: local (dev, saves to disk) | r2 (Cloudflare R2, S3-compatible -- production
    # target on the KVM4 deploy). See app/providers/storage/.
    storage_provider: str = "local"
    storage_local_dir: str = "storage_data"
    # Original library PDFs, one file per source hash (<sha256>.pdf), mounted read-only in production; see api/routes/library.py.
    library_files_dir: str = "/library_files"
    r2_account_id: str | None = None
    r2_access_key_id: str | None = None
    r2_secret_access_key: str | None = None
    r2_bucket_name: str | None = None


settings = Settings()
