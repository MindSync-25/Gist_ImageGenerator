"""
update_endpoint.py — Re-packages inference code and updates the SageMaker
endpoint in-place. Run after any change to src/image/code/*.

Usage:
    python update_endpoint.py
"""

import os, sys, tarfile, time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT))

from dotenv import load_dotenv
load_dotenv(PROJECT_ROOT / ".env")

import boto3

REGION            = os.environ.get("AWS_DEFAULT_REGION") or os.environ["AWS_REGION"]
ACCOUNT           = "521199095818"
ENDPOINT_NAME     = "gist-comic-image-generator-endpoint"
ARTIFACTS_BUCKET  = "gist-sagemaker-artifacts"
S3_KEY            = "flux-schnell/model.tar.gz"
INSTANCE_TYPE     = "ml.g5.2xlarge"
ROLE_ARN          = (
    f"arn:aws:iam::{ACCOUNT}:role/service-role/"
    "AmazonSageMaker-ExecutionRole-20260308T193080"
)
DLC_IMAGE_URI     = (
    "763104351884.dkr.ecr.ap-south-1.amazonaws.com/"
    "huggingface-pytorch-inference:2.1.0-transformers4.37.0-gpu-py310-cu118-ubuntu20.04"
)
CODE_DIR          = PROJECT_ROOT / "src" / "image" / "code"

sess = boto3.Session(
    aws_access_key_id=os.environ["AWS_ACCESS_KEY_ID"],
    aws_secret_access_key=os.environ["AWS_SECRET_ACCESS_KEY"],
    region_name=REGION,
)
sm  = sess.client("sagemaker")
s3  = sess.client("s3")


def package_and_upload():
    tarball = PROJECT_ROOT / "src" / "image" / "model.tar.gz"
    print(f"📦  Packaging {CODE_DIR} → {tarball.name}")
    with tarfile.open(tarball, "w:gz") as tar:
        for f in CODE_DIR.iterdir():
            tar.add(f, arcname=f"code/{f.name}")
            print(f"    + {f.name}")
    print(f"⬆️  Uploading to s3://{ARTIFACTS_BUCKET}/{S3_KEY}")
    s3.upload_file(str(tarball), ARTIFACTS_BUCKET, S3_KEY)
    return f"s3://{ARTIFACTS_BUCKET}/{S3_KEY}"


def update_endpoint(model_data_uri: str):
    ts = int(time.time())
    model_name  = f"gist-flux-model-{ts}"
    cfg_name    = f"gist-flux-cfg-{ts}"

    hf_token = os.environ.get("HF_HUB_TOKEN", "")

    print(f"\n🤖  Creating model: {model_name}")
    sm.create_model(
        ModelName=model_name,
        PrimaryContainer={
            "Image": DLC_IMAGE_URI,
            "ModelDataUrl": model_data_uri,
            "Environment": {
                "HF_MODEL_ID": "black-forest-labs/FLUX.1-schnell",
                "HF_TASK": "text-to-image",
                "HUGGING_FACE_HUB_TOKEN": hf_token,
                "HF_HUB_ENABLE_HF_TRANSFER": "1",
            },
        },
        ExecutionRoleArn=ROLE_ARN,
    )

    print(f"⚙️   Creating endpoint config: {cfg_name}")
    sm.create_endpoint_config(
        EndpointConfigName=cfg_name,
        ProductionVariants=[{
            "VariantName": "primary",
            "ModelName": model_name,
            "InstanceType": INSTANCE_TYPE,
            "InitialInstanceCount": 1,
        }],
    )

    print(f"🔄  Updating endpoint: {ENDPOINT_NAME}")
    sm.update_endpoint(
        EndpointName=ENDPOINT_NAME,
        EndpointConfigName=cfg_name,
    )

    print("\n⏳  Waiting for endpoint to be InService (≈10 min)…")
    start = time.time()
    while True:
        resp   = sm.describe_endpoint(EndpointName=ENDPOINT_NAME)
        status = resp["EndpointStatus"]
        elapsed = int(time.time() - start)
        print(f"    [{elapsed:4d}s]  {status}", flush=True)
        if status == "InService":
            print(f"\n✅  Endpoint InService after {elapsed}s!")
            break
        if status in ("Failed", "OutOfService"):
            reason = resp.get("FailureReason", "unknown")
            print(f"\n❌  Endpoint {status}: {reason}")
            sys.exit(1)
        time.sleep(15)


if __name__ == "__main__":
    uri = package_and_upload()
    update_endpoint(uri)
    print("\n🚀  Done! Run:  python main.py --limit 10")
