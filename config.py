"""
config.py — Central configuration loader for GIST Image Generator.

All environment variables are loaded from the `.env` file once at import time.
Import the `cfg` singleton anywhere in the codebase:

    from config import cfg
    print(cfg.aws_region)
"""

import json
import logging
import os
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import List

from dotenv import load_dotenv

# ─────────────────────────────────────────────────────────────────────────────
#  Bootstrap: locate & load .env
# ─────────────────────────────────────────────────────────────────────────────

# Walk up from this file's location to find the project root (has .env)
_PROJECT_ROOT = Path(__file__).resolve().parent
_ENV_FILE = _PROJECT_ROOT / ".env"

if not _ENV_FILE.exists():
    # Fall back to .env.template hint so developers know what to do
    print(
        f"[config] WARNING: .env not found at {_ENV_FILE}.\n"
        "  Copy .env.template → .env and fill in your values."
    )
else:
    load_dotenv(dotenv_path=_ENV_FILE, override=False)


# ─────────────────────────────────────────────────────────────────────────────
#  Helper utilities
# ─────────────────────────────────────────────────────────────────────────────

def _require(key: str) -> str:
    """Return env var or raise a clear error if missing."""
    value = os.getenv(key, "").strip()
    if not value:
        raise EnvironmentError(
            f"[config] Required environment variable '{key}' is not set. "
            f"Check your .env file."
        )
    return value


def _optional(key: str, default: str = "") -> str:
    return os.getenv(key, default).strip()


def _int(key: str, default: int) -> int:
    try:
        return int(os.getenv(key, str(default)))
    except ValueError:
        return default


def _float(key: str, default: float) -> float:
    try:
        return float(os.getenv(key, str(default)))
    except ValueError:
        return default


def _bool(key: str, default: bool = False) -> bool:
    return os.getenv(key, str(default)).strip().lower() in ("1", "true", "yes")


def _csv_list(key: str, default: str = "") -> List[str]:
    """Parse a comma-separated env var into a list of stripped strings."""
    raw = os.getenv(key, default)
    return [item.strip() for item in raw.split(",") if item.strip()]


# ─────────────────────────────────────────────────────────────────────────────
#  AWS Secrets Manager — fetch DB credentials at runtime (never stored locally)
# ─────────────────────────────────────────────────────────────────────────────

def _build_db_credentials() -> dict:
    """
    Resolve DB credentials in priority order:
      1. AWS Secrets Manager (preferred — fetched live, rotated automatically by AWS)
      2. Individual env vars DB_HOST / DB_USER / DB_PASSWORD (fallback for local dev)

    The Secrets Manager ARN is the only DB-related value needed in .env:
        DB_SECRET_ARN=arn:aws:secretsmanager:ap-south-1:...
    """
    from urllib.parse import quote_plus
    import boto3

    secret_arn = _optional("DB_SECRET_ARN")
    region     = _optional("AWS_REGION", "ap-south-1")
    access_key = _optional("AWS_ACCESS_KEY_ID")
    secret_key = _optional("AWS_SECRET_ACCESS_KEY")

    session_kwargs: dict = {"region_name": region}
    if access_key and secret_key:
        session_kwargs["aws_access_key_id"]     = access_key
        session_kwargs["aws_secret_access_key"] = secret_key

    host = port = dbname = user = password = ""

    if secret_arn:
        try:
            client = boto3.Session(**session_kwargs).client(
                "secretsmanager", region_name=region
            )
            response = client.get_secret_value(SecretId=secret_arn)
            secret   = json.loads(response["SecretString"])
            host     = secret.get("host",     "") or _optional("DB_HOST")
            port     = int(secret.get("port",  0)  or _optional("DB_PORT", "5432"))
            dbname   = secret.get("dbname",   "") or _optional("DB_NAME", "postgres")
            user     = secret.get("username", "")
            password = secret.get("password", "")
            print("[config] [OK] DB credentials fetched from AWS Secrets Manager")
        except Exception as exc:
            print(f"[config] WARNING: Secrets Manager fetch failed ({exc}). Falling back to env vars.")
            secret_arn = ""

    if not secret_arn:
        host     = _optional("DB_HOST")
        port     = _int("DB_PORT", 5432)
        dbname   = _optional("DB_NAME",  "postgres")
        user     = _optional("DB_USER",  "gist_admin")
        password = _optional("DB_PASSWORD", "")
        print("[config] [INFO] DB credentials loaded from environment variables (dev fallback)")

    # Build SQLAlchemy connection string — password is URL-encoded automatically
    conn_str = (
        _optional("DB_CONNECTION_STRING")
        or f"postgresql+psycopg2://{user}:{quote_plus(password)}@{host}:{port}/{dbname}"
    )

    return {
        "host":              host,
        "port":              port,
        "dbname":            dbname,
        "user":              user,
        "password":          password,
        "connection_string": conn_str,
    }


# ─────────────────────────────────────────────────────────────────────────────
#  Configuration dataclass
# ─────────────────────────────────────────────────────────────────────────────

@dataclass(frozen=True)
class AppConfig:
    # ── Application ──────────────────────────────────────────────────────────
    app_env: str
    log_level: str
    log_file: Path
    project_root: Path

    # ── AWS Core ─────────────────────────────────────────────────────────────
    aws_region: str
    aws_access_key_id: str
    aws_secret_access_key: str
    aws_profile: str                    # optional; empty string = not used

    # ── AWS Bedrock (Claude Haiku) ────────────────────────────────────────────
    bedrock_model_id: str
    bedrock_max_tokens: int
    bedrock_temperature: float
    bedrock_endpoint_url: str           # optional override

    # ── Fal.ai — FLUX.1-schnell image generation ───────────────────────────────
    fal_key: str

    # ── AWS SageMaker ─────────────────────────────────────────────────────────
    sagemaker_endpoint_name: str
    sagemaker_content_type: str
    sagemaker_accept: str

    # ── AWS S3 ────────────────────────────────────────────────────────────────
    s3_bucket_name: str
    s3_key_prefix: str
    s3_acl: str
    s3_signed_url_expiry: int

    # ── AWS RDS PostgreSQL ─────────────────────────────────────────────────────
    db_secret_arn: str          # Secrets Manager ARN — source of truth for DB creds
    db_connection_string: str
    db_host: str
    db_port: int
    db_name: str
    db_user: str
    db_password: str            # fetched live from Secrets Manager, NOT stored in .env
    db_pool_size: int
    db_max_overflow: int
    db_pool_timeout: int

    # ── RSS Feeds ─────────────────────────────────────────────────────────────
    rss_feed_urls: List[str]
    rss_max_articles_per_feed: int
    rss_fetch_timeout: int

    # ── Derived helpers ───────────────────────────────────────────────────────
    @property
    def is_production(self) -> bool:
        return self.app_env.lower() == "production"

    @property
    def is_development(self) -> bool:
        return self.app_env.lower() == "development"

    @property
    def boto3_session_kwargs(self) -> dict:
        """
        Keyword arguments for boto3.Session().
        Prefers key/secret if provided; falls back to named profile.
        """
        kwargs: dict = {"region_name": self.aws_region}
        if self.aws_access_key_id and self.aws_secret_access_key:
            kwargs["aws_access_key_id"] = self.aws_access_key_id
            kwargs["aws_secret_access_key"] = self.aws_secret_access_key
        elif self.aws_profile:
            kwargs["profile_name"] = self.aws_profile
        return kwargs


# ─────────────────────────────────────────────────────────────────────────────
#  Build singleton
# ─────────────────────────────────────────────────────────────────────────────

def _build_config() -> AppConfig:
    log_file_rel = _optional("LOG_FILE", "logs/gist.log")

    # Fetch DB credentials once at startup from Secrets Manager (or env var fallback)
    _db = _build_db_credentials()

    return AppConfig(
        # Application
        app_env=_optional("APP_ENV", "development"),
        log_level=_optional("LOG_LEVEL", "INFO").upper(),
        log_file=_PROJECT_ROOT / log_file_rel,
        project_root=_PROJECT_ROOT,

        # AWS Core
        aws_region=_optional("AWS_REGION", "ap-south-1"),
        aws_access_key_id=_optional("AWS_ACCESS_KEY_ID"),
        aws_secret_access_key=_optional("AWS_SECRET_ACCESS_KEY"),
        aws_profile=_optional("AWS_PROFILE"),

        # Bedrock
        bedrock_model_id=_optional(
            "BEDROCK_MODEL_ID",
            "anthropic.claude-3-haiku-20240307-v1:0",
        ),
        bedrock_max_tokens=_int("BEDROCK_MAX_TOKENS", 512),
        bedrock_temperature=_float("BEDROCK_TEMPERATURE", 0.9),
        bedrock_endpoint_url=_optional("BEDROCK_ENDPOINT_URL"),

        # Fal.ai
        fal_key=_optional("FAL_KEY"),

        # SageMaker
        sagemaker_endpoint_name=_optional(
            "SAGEMAKER_ENDPOINT_NAME",
            "gist-comic-image-generator-endpoint",
        ),
        sagemaker_content_type=_optional("SAGEMAKER_CONTENT_TYPE", "application/json"),
        sagemaker_accept=_optional("SAGEMAKER_ACCEPT", "application/json"),

        # S3
        s3_bucket_name=_optional("S3_BUCKET_NAME", "gist-comic-images"),
        s3_key_prefix=_optional("S3_KEY_PREFIX", "comics/"),
        s3_acl=_optional("S3_ACL", "private"),
        s3_signed_url_expiry=_int("S3_SIGNED_URL_EXPIRY", 3600),

        # RDS PostgreSQL — credentials fetched live from Secrets Manager
        db_secret_arn=_optional("DB_SECRET_ARN"),
        db_connection_string=_db["connection_string"],
        db_host=_db["host"],
        db_port=_db["port"],
        db_name=_db["dbname"],
        db_user=_db["user"],
        db_password=_db["password"],
        db_pool_size=_int("DB_POOL_SIZE", 5),
        db_max_overflow=_int("DB_MAX_OVERFLOW", 10),
        db_pool_timeout=_int("DB_POOL_TIMEOUT", 30),

        # RSS
        rss_feed_urls=_csv_list(
            "RSS_FEED_URLS",
            "https://feeds.feedburner.com/ndtvnews-india-news,"
            "https://timesofindia.indiatimes.com/rssfeeds/296589292.cms,"
            "https://www.thehindu.com/news/national/feeder/default.rss,"
            "https://indianexpress.com/feed/,"
            "https://scroll.in/feed",
        ),
        rss_max_articles_per_feed=_int("RSS_MAX_ARTICLES_PER_FEED", 5),
        rss_fetch_timeout=_int("RSS_FETCH_TIMEOUT", 10),
    )


#: Global singleton — import this everywhere
cfg: AppConfig = _build_config()


# ─────────────────────────────────────────────────────────────────────────────
#  Logging setup (call once at app startup)
# ─────────────────────────────────────────────────────────────────────────────

_logging_configured = False

def setup_logging() -> logging.Logger:
    """
    Configure root logger with console + rotating file handlers.
    Safe to call multiple times — handlers are only added once.
    """
    global _logging_configured
    if _logging_configured:
        return logging.getLogger()
    _logging_configured = True

    try:
        from logging.handlers import RotatingFileHandler
        import colorlog  # optional pretty console logs

        # Ensure log directory exists
        cfg.log_file.parent.mkdir(parents=True, exist_ok=True)

        root = logging.getLogger()
        root.setLevel(cfg.log_level)

        # Silence noisy third-party loggers
        logging.getLogger("urllib3.connectionpool").setLevel(logging.ERROR)
        logging.getLogger("botocore").setLevel(logging.WARNING)
        logging.getLogger("boto3").setLevel(logging.WARNING)
        logging.getLogger("trafilatura").setLevel(logging.WARNING)

        # Console handler with colour
        console_fmt = colorlog.ColoredFormatter(
            "%(log_color)s%(asctime)s [%(levelname)-8s] %(name)s: %(message)s",
            datefmt="%H:%M:%S",
        )
        console_handler = logging.StreamHandler(sys.stdout)
        console_handler.setFormatter(console_fmt)

        # Rotating file handler (10 MB × 5 backups)
        file_fmt = logging.Formatter(
            "%(asctime)s [%(levelname)-8s] %(name)s: %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )
        file_handler = RotatingFileHandler(
            cfg.log_file, maxBytes=10 * 1024 * 1024, backupCount=5, encoding="utf-8"
        )
        file_handler.setFormatter(file_fmt)

        root.addHandler(console_handler)
        root.addHandler(file_handler)

        logger = logging.getLogger("gist.config")
        logger.info(
            "Logging initialised | env=%s | level=%s | file=%s",
            cfg.app_env,
            cfg.log_level,
            cfg.log_file,
        )
        return root

    except ImportError:
        # colorlog not installed — plain logging
        logging.basicConfig(
            level=cfg.log_level,
            format="%(asctime)s [%(levelname)-8s] %(name)s: %(message)s",
        )
        return logging.getLogger()


# ─────────────────────────────────────────────────────────────────────────────
#  Quick sanity-check when run directly
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import pprint

    setup_logging()
    log = logging.getLogger("gist.config")
    log.info("Config loaded successfully.")

    # Print non-sensitive fields only
    safe = {
        "app_env": cfg.app_env,
        "aws_region": cfg.aws_region,
        "bedrock_model_id": cfg.bedrock_model_id,
        "bedrock_max_tokens": cfg.bedrock_max_tokens,
        "bedrock_temperature": cfg.bedrock_temperature,
        "sagemaker_endpoint_name": cfg.sagemaker_endpoint_name,
        "s3_bucket_name": cfg.s3_bucket_name,
        "s3_key_prefix": cfg.s3_key_prefix,
        "db_host": cfg.db_host,
        "db_port": cfg.db_port,
        "db_name": cfg.db_name,
        "rss_feed_urls": cfg.rss_feed_urls,
        "rss_max_articles_per_feed": cfg.rss_max_articles_per_feed,
    }
    pprint.pprint(safe, indent=2)
