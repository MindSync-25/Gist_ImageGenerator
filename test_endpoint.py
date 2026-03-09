import boto3, json, base64, os
from botocore.config import Config
from dotenv import load_dotenv

load_dotenv()

sm = boto3.Session(
    aws_access_key_id=os.environ["AWS_ACCESS_KEY_ID"],
    aws_secret_access_key=os.environ["AWS_SECRET_ACCESS_KEY"],
    region_name="ap-south-1"
).client("sagemaker-runtime", config=Config(read_timeout=300))  # 5 min timeout for image gen

payload = {
    "prompt": "A cartoon Indian politician giving a speech, comic style",
    "width": 512,
    "height": 512,
    "num_inference_steps": 4,
    "guidance_scale": 0.0,
    "seed": 42
}

print("Invoking FLUX endpoint...")
resp = sm.invoke_endpoint(
    EndpointName="gist-comic-image-generator-endpoint",
    ContentType="application/json",
    Accept="application/json",
    Body=json.dumps(payload)
)
result = json.loads(resp["Body"].read())
img_bytes = base64.b64decode(result["image_base64"])

with open("test_output.png", "wb") as f:
    f.write(img_bytes)

print(f"SUCCESS! Image saved → test_output.png ({len(img_bytes)//1024} KB)")
print(f"Inference time: {result['inference_time_seconds']:.1f}s")
