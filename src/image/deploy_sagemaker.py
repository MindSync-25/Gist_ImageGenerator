"""
deploy_sagemaker.py — One-time script to deploy FLUX.1-schnell to SageMaker.

Run this ONCE from your local machine:
    python src/image/deploy_sagemaker.py

Prerequisites — FLUX.1-schnell is a GATED model on HuggingFace:
    1. Create/login to https://huggingface.co
    2. Go to https://huggingface.co/black-forest-labs/FLUX.1-schnell
       and click "Agree and access repository" to accept the license
    3. Create a Read token at https://huggingface.co/settings/tokens
    4. Add  HF_HUB_TOKEN=<your_token>  to your .env file

What it does:
    1. Packages src/image/code/ (inference.py + requirements.txt) → tar.gz
    2. Uploads the package to S3
    3. Creates a SageMaker Model pointing to the HuggingFace DLC image
    4. Creates an EndpointConfig (ml.g5.2xlarge — 1x A10G 24GB GPU)
    5. Creates the Endpoint (takes ~10-15 minutes)
    6. Updates SAGEMAKER_ENDPOINT_NAME in your .env automatically

Cost note:
    ml.g5.2xlarge ≈ $1.52/hr in ap-south-1.
    Delete the endpoint when not in use:
        python src/image/deploy_sagemaker.py --delete
"""

import argparse
import os
import sys
import tarfile
import time
from pathlib import Path

# ── Make project root importable ─────────────────────────────────────────────
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from config import cfg, setup_logging  # noqa: E402

setup_logging()
import logging
log = logging.getLogger("gist.deploy_sagemaker")

# ─────────────────────────────────────────────────────────────────────────────
#  Constants
# ─────────────────────────────────────────────────────────────────────────────

ENDPOINT_NAME      = "gist-comic-image-generator-endpoint"
MODEL_NAME         = "gist-flux-schnell-model"
ENDPOINT_CFG_NAME  = "gist-flux-schnell-cfg"
INSTANCE_TYPE      = "ml.g5.2xlarge"    # 1x A10G 24GB — fits FLUX.1-schnell
INSTANCE_COUNT     = 1                  # 1 GPU for test; bump to 3 for full 600-article prod runs
HF_MODEL_ID        = "black-forest-labs/FLUX.1-schnell"

ROLE_ARN = (
    "arn:aws:iam::521199095818:role/service-role/"
    "AmazonSageMaker-ExecutionRole-20260308T193080"
)

# HuggingFace PyTorch Inference DLC for ap-south-1
# PyTorch 2.6 | CUDA 12.4 | Python 3.12 | transformers 4.51
# New-style toolkit (2.x) — uses transformers.utils not file_utils, satisfies PyTorch>=2.4 requirement
DLC_IMAGE_URI = (
    "763104351884.dkr.ecr.ap-south-1.amazonaws.com/"
    "huggingface-pytorch-inference:2.6.0-transformers4.51.3-gpu-py312-cu124-ubuntu22.04-v2.3"
)

CODE_DIR         = PROJECT_ROOT / "src" / "image" / "code"
S3_ARTIFACTS_BUCKET = "gist-sagemaker-artifacts"   # must be in ap-south-1 (same region as SageMaker)
S3_PREFIX           = "flux-schnell"


# ─────────────────────────────────────────────────────────────────────────────
#  Helpers
# ─────────────────────────────────────────────────────────────────────────────

def _boto3_client(service: str):
    import boto3
    return boto3.Session(**cfg.boto3_session_kwargs).client(service, region_name=cfg.aws_region)


def _package_code() -> Path:
    """Tar the code/ directory into a model.tar.gz for SageMaker."""
    tarball = PROJECT_ROOT / "src" / "image" / "model.tar.gz"
    log.info("Packaging code → %s", tarball)
    with tarfile.open(tarball, "w:gz") as tar:
        for f in CODE_DIR.iterdir():
            tar.add(f, arcname=f"code/{f.name}")
            log.info("  + %s", f.name)
    return tarball


def _upload_to_s3(tarball: Path) -> str:
    """Upload model.tar.gz to the ap-south-1 SageMaker artifacts bucket."""
    import boto3
    s3 = boto3.Session(**cfg.boto3_session_kwargs).client("s3", region_name=cfg.aws_region)
    key = f"{S3_PREFIX}/model.tar.gz"
    log.info("Uploading to s3://%s/%s ...", S3_ARTIFACTS_BUCKET, key)
    s3.upload_file(str(tarball), S3_ARTIFACTS_BUCKET, key)
    uri = f"s3://{S3_ARTIFACTS_BUCKET}/{key}"
    log.info("Uploaded → %s", uri)
    return uri


def _get_hf_token() -> str:
    """Read HuggingFace token from env. Exits with a helpful message if missing or invalid."""
    token = os.environ.get("HF_HUB_TOKEN", "").strip()
    if not token or token == "PASTE_YOUR_HF_TOKEN_HERE" or not token.startswith("hf_"):
        print("\n❌  HF_HUB_TOKEN is missing or still set to the placeholder in your .env file!")
        print("\n   FLUX.1-schnell is a GATED model — you must:")
        print("   1. Accept the license at:")
        print("      https://huggingface.co/black-forest-labs/FLUX.1-schnell")
        print("   2. Create a Read token at:")
        print("      https://huggingface.co/settings/tokens")
        print("   3. Set in your .env file:")
        print("      HF_HUB_TOKEN=hf_xxxxxxxxxxxxxxxxxxxx  (must start with hf_)\n")
        sys.exit(1)
    log.info("HuggingFace token loaded ✔ (ends with ...%s)", token[-4:])
    return token


def _create_model(sm, model_data_uri: str):
    log.info("Creating SageMaker Model: %s", MODEL_NAME)
    try:
        sm.delete_model(ModelName=MODEL_NAME)
        log.info("Deleted existing model %s", MODEL_NAME)
    except sm.exceptions.ClientError:
        pass

    hf_token = _get_hf_token()

    sm.create_model(
        ModelName=MODEL_NAME,
        PrimaryContainer={
            "Image":        DLC_IMAGE_URI,
            "ModelDataUrl": model_data_uri,
            "Environment": {
                "HF_MODEL_ID":              HF_MODEL_ID,
                "HF_TASK":                  "text-to-image",
                "HUGGING_FACE_HUB_TOKEN":   hf_token,   # required for gated model
                "HF_HUB_ENABLE_HF_TRANSFER": "0",       # disable fast transfer — DLC sets it to 1 by default but hf_transfer isn't pre-installed
                "SAGEMAKER_CONTAINER_LOG_LEVEL": "20",
                "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",  # reduce CUDA memory fragmentation
            },
        },
        ExecutionRoleArn=ROLE_ARN,
    )
    log.info("Model created ✔")


def _create_endpoint_config(sm):
    log.info("Creating EndpointConfig: %s", ENDPOINT_CFG_NAME)
    try:
        sm.delete_endpoint_config(EndpointConfigName=ENDPOINT_CFG_NAME)
    except sm.exceptions.ClientError:
        pass

    sm.create_endpoint_config(
        EndpointConfigName=ENDPOINT_CFG_NAME,
        ProductionVariants=[{
            "VariantName":          "AllTraffic",
            "ModelName":            MODEL_NAME,
            "InstanceType":         INSTANCE_TYPE,
            "InitialInstanceCount": INSTANCE_COUNT,
        }],
    )
    log.info("EndpointConfig created ✔")


def _create_endpoint(sm):
    log.info("Creating Endpoint: %s  (this takes ~10-15 minutes...)", ENDPOINT_NAME)

    # Check if endpoint already exists
    try:
        resp = sm.describe_endpoint(EndpointName=ENDPOINT_NAME)
        status = resp["EndpointStatus"]
        if status == "InService":
            log.info("Endpoint already InService ✔ — nothing to do.")
            return
        elif status in ("Creating", "Updating"):
            log.info("Endpoint is %s — waiting for it to become InService...", status)
            _wait_for_endpoint(sm)
            return
        else:
            log.info("Endpoint exists with status '%s' — deleting and recreating.", status)
            sm.delete_endpoint(EndpointName=ENDPOINT_NAME)
            _wait_deleted(sm)
    except sm.exceptions.ClientError:
        pass  # endpoint doesn't exist yet

    sm.create_endpoint(
        EndpointName=ENDPOINT_NAME,
        EndpointConfigName=ENDPOINT_CFG_NAME,
    )
    _wait_for_endpoint(sm)


def _wait_for_endpoint(sm, poll_secs: int = 30):
    log.info("Waiting for endpoint to become InService...")
    start = time.time()
    while True:
        resp   = sm.describe_endpoint(EndpointName=ENDPOINT_NAME)
        status = resp["EndpointStatus"]
        elapsed = int(time.time() - start)
        log.info("  [%ds] Status: %s", elapsed, status)
        if status == "InService":
            log.info("Endpoint is InService ✔  (took %ds)", elapsed)
            return
        if status == "Failed":
            reason = resp.get("FailureReason", "unknown")
            raise RuntimeError(f"Endpoint creation FAILED: {reason}")
        time.sleep(poll_secs)


def _wait_deleted(sm, poll_secs: int = 15):
    log.info("Waiting for old endpoint to be deleted...")
    while True:
        try:
            sm.describe_endpoint(EndpointName=ENDPOINT_NAME)
            time.sleep(poll_secs)
        except sm.exceptions.ClientError:
            log.info("Old endpoint deleted ✔")
            return


def _update_env_file(endpoint_name: str):
    """Write the real endpoint name into .env."""
    env_path = PROJECT_ROOT / ".env"
    if not env_path.exists():
        log.warning(".env not found — skipping update")
        return

    lines = env_path.read_text(encoding="utf-8").splitlines()
    updated = []
    for line in lines:
        if line.startswith("SAGEMAKER_ENDPOINT_NAME="):
            updated.append(f"SAGEMAKER_ENDPOINT_NAME={endpoint_name}")
        else:
            updated.append(line)
    env_path.write_text("\n".join(updated) + "\n", encoding="utf-8")
    log.info(".env updated → SAGEMAKER_ENDPOINT_NAME=%s", endpoint_name)


def _delete_endpoint():
    """Tear down the endpoint to stop billing."""
    sm = _boto3_client("sagemaker")
    log.info("Deleting endpoint %s ...", ENDPOINT_NAME)
    try:
        sm.delete_endpoint(EndpointName=ENDPOINT_NAME)
        log.info("Endpoint deletion initiated.")
    except Exception as exc:
        log.error("Could not delete endpoint: %s", exc)
    try:
        sm.delete_endpoint_config(EndpointConfigName=ENDPOINT_CFG_NAME)
        log.info("EndpointConfig deleted.")
    except Exception:
        pass
    try:
        sm.delete_model(ModelName=MODEL_NAME)
        log.info("Model deleted.")
    except Exception:
        pass


# ─────────────────────────────────────────────────────────────────────────────
#  Entry point
# ─────────────────────────────────────────────────────────────────────────────

def deploy():
    print("\n🚀  GIST — Deploying FLUX.1-schnell to SageMaker (Mumbai)\n")
    print(f"   Model      : {HF_MODEL_ID}")
    print(f"   Instance   : {INSTANCE_TYPE}  (~$1.52/hr)")
    print(f"   Endpoint   : {ENDPOINT_NAME}")
    print(f"   Role       : {ROLE_ARN}\n")

    sm      = _boto3_client("sagemaker")
    tarball = _package_code()
    s3_uri  = _upload_to_s3(tarball)

    _create_model(sm, s3_uri)
    _create_endpoint_config(sm)
    _create_endpoint(sm)
    _update_env_file(ENDPOINT_NAME)

    print(f"\n✅  Endpoint '{ENDPOINT_NAME}' is InService and ready!\n")
    print("   ⚠️  Remember to delete the endpoint when not in use:")
    print("   python src/image/deploy_sagemaker.py --delete\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Deploy / teardown FLUX.1-schnell on SageMaker")
    parser.add_argument("--delete", action="store_true", help="Delete the endpoint to stop billing")
    args = parser.parse_args()

    if args.delete:
        _delete_endpoint()
    else:
        deploy()
