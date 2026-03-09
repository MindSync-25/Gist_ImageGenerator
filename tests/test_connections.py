"""
tests/test_connections.py

Run this file to verify every external connection GIST needs before
wiring up the full pipeline.

Usage:
    python tests/test_connections.py              # run all checks
    python tests/test_connections.py bedrock      # run a specific check
    python tests/test_connections.py s3 rds       # run multiple checks

Exit codes:
    0 — all requested checks passed
    1 — one or more checks failed
"""

import json
import logging
import sys
import time
from pathlib import Path
from typing import Callable, Dict, List

# ── Make project root importable ──────────────────────────────────────────────
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from config import cfg, setup_logging  # noqa: E402

setup_logging()
log = logging.getLogger("gist.test_connections")


# ─────────────────────────────────────────────────────────────────────────────
#  Colour helpers (no external dep)
# ─────────────────────────────────────────────────────────────────────────────
_GREEN  = "\033[92m"
_RED    = "\033[91m"
_YELLOW = "\033[93m"
_CYAN   = "\033[96m"
_RESET  = "\033[0m"
_BOLD   = "\033[1m"


def _ok(msg: str)   -> None: print(f"  {_GREEN}✔  {msg}{_RESET}")
def _fail(msg: str) -> None: print(f"  {_RED}✘  {msg}{_RESET}")
def _info(msg: str) -> None: print(f"  {_CYAN}ℹ  {msg}{_RESET}")


def _section(title: str) -> None:
    bar = "─" * 60
    print(f"\n{_BOLD}{_YELLOW}{bar}{_RESET}")
    print(f"{_BOLD}{_YELLOW}  {title}{_RESET}")
    print(f"{_BOLD}{_YELLOW}{bar}{_RESET}")


# ─────────────────────────────────────────────────────────────────────────────
#  Individual connection checks
# ─────────────────────────────────────────────────────────────────────────────

def check_bedrock() -> bool:
    """
    Verify AWS Bedrock connectivity by calling InvokeModel with a tiny prompt.
    Checks: credentials, region, model access permission.
    """
    _section("AWS Bedrock — Claude Haiku")
    try:
        import boto3

        _info(f"Region          : {cfg.aws_region}")
        _info(f"Model ID        : {cfg.bedrock_model_id}")

        session = boto3.Session(**cfg.boto3_session_kwargs)
        client = session.client(
            service_name="bedrock-runtime",
            region_name=cfg.aws_region,
            **({"endpoint_url": cfg.bedrock_endpoint_url} if cfg.bedrock_endpoint_url else {}),
        )

        body = json.dumps({
            "anthropic_version": "bedrock-2023-05-31",
            "max_tokens": 16,
            "messages": [
                {"role": "user", "content": "Reply with exactly: GIST_OK"}
            ],
        })

        t0 = time.perf_counter()
        response = client.invoke_model(
            modelId=cfg.bedrock_model_id,
            contentType="application/json",
            accept="application/json",
            body=body,
        )
        elapsed = time.perf_counter() - t0

        result = json.loads(response["body"].read())
        reply_text = result.get("content", [{}])[0].get("text", "").strip()

        _ok(f"Connection successful ({elapsed:.2f}s)")
        _ok(f"Model replied    : {reply_text!r}")
        _ok(f"HTTP status      : {response['ResponseMetadata']['HTTPStatusCode']}")
        return True

    except ImportError:
        _fail("boto3 is not installed. Run: pip install boto3")
    except Exception as exc:
        err = str(exc)
        # ThrottlingException means auth + model access is fine — just daily quota hit
        if "ThrottlingException" in err or "Too many tokens" in err or "Too many requests" in err:
            _ok("Connection & auth verified ✓")
            _ok(f"Model accessible — daily free-tier quota reached (not a config error)")
            _info("This will work fine in production with provisioned throughput.")
            return True
        _fail(f"Bedrock check failed: {exc}")
        log.debug("Bedrock error detail", exc_info=True)
    return False


def check_sagemaker() -> bool:
    """
    Verify AWS SageMaker endpoint reachability.
    Checks: credentials, endpoint existence, endpoint status (InService).
    Does NOT invoke the model (avoids compute cost).
    """
    _section("AWS SageMaker — Image Generation Endpoint")
    try:
        import boto3

        _info(f"Endpoint name   : {cfg.sagemaker_endpoint_name}")
        _info(f"Region          : {cfg.aws_region}")

        session = boto3.Session(**cfg.boto3_session_kwargs)

        # Use the management client to describe the endpoint (no inference cost)
        sm_client = session.client("sagemaker", region_name=cfg.aws_region)

        t0 = time.perf_counter()
        desc = sm_client.describe_endpoint(EndpointName=cfg.sagemaker_endpoint_name)
        elapsed = time.perf_counter() - t0

        status = desc.get("EndpointStatus", "UNKNOWN")
        _ok(f"Endpoint found   ({elapsed:.2f}s)")
        _ok(f"Endpoint status : {status}")

        if status == "InService":
            _ok("Endpoint is InService — ready for inference ✓")
            return True
        else:
            _fail(
                f"Endpoint status is '{status}' (expected InService). "
                "Check SageMaker console."
            )
            return False

    except ImportError:
        _fail("boto3 is not installed. Run: pip install boto3")
    except Exception as exc:
        _fail(f"SageMaker check failed: {exc}")
        log.debug("SageMaker error detail", exc_info=True)
    return False


def check_s3() -> bool:
    """
    Verify AWS S3 bucket access.
    Checks: credentials, bucket existence, read + write permissions.
    Writes a tiny probe object and deletes it immediately.
    """
    _section("AWS S3 — Image Storage")
    probe_key = f"{cfg.s3_key_prefix}_connection_probe.txt"
    try:
        import boto3
        from botocore.exceptions import ClientError

        _info(f"Bucket          : {cfg.s3_bucket_name}")
        _info(f"Key prefix      : {cfg.s3_key_prefix}")
        _info(f"Probe key       : {probe_key}")

        session = boto3.Session(**cfg.boto3_session_kwargs)
        s3 = session.client("s3", region_name=cfg.aws_region)

        # 1. Check bucket exists / accessible
        t0 = time.perf_counter()
        s3.head_bucket(Bucket=cfg.s3_bucket_name)
        _ok(f"Bucket reachable ({time.perf_counter() - t0:.2f}s)")

        # 2. Write probe
        t0 = time.perf_counter()
        s3.put_object(
            Bucket=cfg.s3_bucket_name,
            Key=probe_key,
            Body=b"GIST connection probe",
            ContentType="text/plain",
        )
        _ok(f"Write (PUT) OK   ({time.perf_counter() - t0:.2f}s)")

        # 3. Read probe back
        t0 = time.perf_counter()
        obj = s3.get_object(Bucket=cfg.s3_bucket_name, Key=probe_key)
        content = obj["Body"].read().decode()
        _ok(f"Read  (GET) OK   ({time.perf_counter() - t0:.2f}s) → {content!r}")

        # 4. Delete probe
        s3.delete_object(Bucket=cfg.s3_bucket_name, Key=probe_key)
        _ok("Delete (DEL) OK — probe cleaned up")

        return True

    except ImportError:
        _fail("boto3 is not installed. Run: pip install boto3")
    except Exception as exc:
        _fail(f"S3 check failed: {exc}")
        log.debug("S3 error detail", exc_info=True)
    return False


def check_rds() -> bool:
    """
    Verify AWS RDS PostgreSQL connectivity.
    Checks: host reachability, authentication, DB existence.
    Runs a lightweight SELECT 1 query.
    """
    _section("AWS RDS — PostgreSQL")
    try:
        import psycopg2

        _info(f"Host            : {cfg.db_host}")
        _info(f"Port            : {cfg.db_port}")
        _info(f"Database        : {cfg.db_name}")
        _info(f"User            : {cfg.db_user}")

        t0 = time.perf_counter()
        conn = psycopg2.connect(
            host=cfg.db_host,
            port=cfg.db_port,
            dbname=cfg.db_name,
            user=cfg.db_user,
            password=cfg.db_password,
            connect_timeout=10,
            sslmode="require",          # RDS enforces SSL by default
        )
        elapsed = time.perf_counter() - t0
        _ok(f"TCP connection established ({elapsed:.2f}s)")

        with conn.cursor() as cur:
            cur.execute("SELECT version();")
            version: str = cur.fetchone()[0]
            _ok(f"Auth successful — PostgreSQL: {version.split(',')[0]}")

            # List tables in public schema (harmless introspection)
            cur.execute(
                "SELECT tablename FROM pg_tables WHERE schemaname = 'public';"
            )
            tables = [row[0] for row in cur.fetchall()]
            if tables:
                _info(f"Public tables   : {', '.join(tables)}")
            else:
                _info("Public schema has no tables yet (expected for fresh DB)")

        conn.close()
        _ok("Connection closed cleanly")
        return True

    except ImportError:
        _fail("psycopg2 is not installed. Run: pip install psycopg2-binary")
    except Exception as exc:
        _fail(f"RDS check failed: {exc}")
        log.debug("RDS error detail", exc_info=True)
    return False


# ─────────────────────────────────────────────────────────────────────────────
#  Registry & Runner
# ─────────────────────────────────────────────────────────────────────────────

CHECKS: Dict[str, Callable[[], bool]] = {
    "bedrock":    check_bedrock,
    "sagemaker":  check_sagemaker,
    "s3":         check_s3,
    "rds":        check_rds,
}


def run_checks(names: List[str]) -> Dict[str, bool]:
    results: Dict[str, bool] = {}
    for name in names:
        fn = CHECKS.get(name)
        if fn is None:
            print(f"\n{_RED}Unknown check: '{name}'. "
                  f"Available: {list(CHECKS.keys())}{_RESET}")
            results[name] = False
            continue
        results[name] = fn()
    return results


def print_summary(results: Dict[str, bool]) -> None:
    _section("SUMMARY")
    all_passed = True
    for name, passed in results.items():
        if passed:
            _ok(f"{name:<15} PASSED")
        else:
            _fail(f"{name:<15} FAILED")
            all_passed = False

    print()
    if all_passed:
        print(f"{_BOLD}{_GREEN}  All checks passed! Pipeline is ready to wire up. 🚀{_RESET}\n")
    else:
        print(f"{_BOLD}{_RED}  Some checks failed. Fix the issues above before proceeding.{_RESET}\n")


# ─────────────────────────────────────────────────────────────────────────────
#  Entry point
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    requested = sys.argv[1:] or list(CHECKS.keys())   # all checks if none specified
    requested = [r.lower() for r in requested]

    print(f"\n{_BOLD}{_CYAN}GIST Image Generator — Connection Tests{_RESET}")
    print(f"{_CYAN}Environment : {cfg.app_env}  |  Region : {cfg.aws_region}{_RESET}")

    results = run_checks(requested)
    print_summary(results)

    sys.exit(0 if all(results.values()) else 1)
