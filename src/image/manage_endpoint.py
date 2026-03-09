"""
manage_endpoint.py — Start, stop and auto-delete the SageMaker endpoint.

Usage:
    python src/image/manage_endpoint.py status
    python src/image/manage_endpoint.py start
    python src/image/manage_endpoint.py stop
    python src/image/manage_endpoint.py start --auto-delete 2   # auto-delete after 2 hours

Context manager usage (recommended — used by the pipeline):
    from src.image.manage_endpoint import endpoint_session

    with endpoint_session():
        # endpoint starts here
        generate_comics()
        # endpoint is DELETED here automatically, even if an error occurs
"""

import argparse
import sys
import threading
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from config import cfg, setup_logging  # noqa: E402

setup_logging()
import logging
log = logging.getLogger("gist.manage_endpoint")

ENDPOINT_NAME     = "gist-comic-image-generator-endpoint"
ENDPOINT_CFG_NAME = "gist-flux-schnell-cfg"
MODEL_NAME        = "gist-flux-schnell-model"


# ─────────────────────────────────────────────────────────────────────────────
#  Helpers
# ─────────────────────────────────────────────────────────────────────────────

def _sm_client():
    import boto3
    return boto3.Session(**cfg.boto3_session_kwargs).client("sagemaker", region_name=cfg.aws_region)


def _get_status() -> str:
    """Return endpoint status string, or 'NOT_FOUND' if it doesn't exist."""
    sm = _sm_client()
    try:
        resp = sm.describe_endpoint(EndpointName=ENDPOINT_NAME)
        return resp["EndpointStatus"]
    except sm.exceptions.ClientError:
        return "NOT_FOUND"


# ─────────────────────────────────────────────────────────────────────────────
#  Commands
# ─────────────────────────────────────────────────────────────────────────────

def cmd_status():
    status = _get_status()
    icons  = {
        "InService":  "✅",
        "Creating":   "⏳",
        "Updating":   "🔄",
        "Failed":     "❌",
        "Deleting":   "🗑️",
        "NOT_FOUND":  "💤",
    }
    icon = icons.get(status, "❓")
    print(f"\n  {icon}  Endpoint : {ENDPOINT_NAME}")
    print(f"      Status   : {status}")
    if status == "InService":
        print("      Billing  : 💰 RUNNING (~$1.52/hr)")
    elif status == "NOT_FOUND":
        print("      Billing  : ✅ NOT running (no cost)")
    print()


def cmd_start(auto_delete_hours: float = 0.0):
    from src.image.deploy_sagemaker import deploy  # reuse deploy logic

    status = _get_status()

    if status == "InService":
        print(f"\n✅  Endpoint already InService — nothing to deploy.\n")
    elif status == "NOT_FOUND":
        deploy()
    elif status in ("Creating", "Updating"):
        print(f"\n⏳  Endpoint is already {status}. Waiting...\n")
        _wait_for_inservice()
    else:
        print(f"\n⚠️  Endpoint status is '{status}'. Try stopping first, then start again.\n")
        return

    if auto_delete_hours > 0:
        _schedule_auto_delete(auto_delete_hours)


def cmd_stop():
    status = _get_status()
    if status == "NOT_FOUND":
        print("\n💤  Endpoint is already stopped — no cost running.\n")
        return

    print(f"\n🗑️  Stopping endpoint '{ENDPOINT_NAME}' to save costs...")
    sm = _sm_client()

    try:
        sm.delete_endpoint(EndpointName=ENDPOINT_NAME)
        print("   Endpoint deletion initiated...")
    except Exception as exc:
        print(f"   ⚠️  Could not delete endpoint: {exc}")

    # Wait for deletion
    while True:
        s = _get_status()
        if s == "NOT_FOUND":
            break
        print(f"   Status: {s} — waiting...")
        time.sleep(15)

    # Also clean up config and model to keep account tidy
    try:
        sm.delete_endpoint_config(EndpointConfigName=ENDPOINT_CFG_NAME)
    except Exception:
        pass
    try:
        sm.delete_model(ModelName=MODEL_NAME)
    except Exception:
        pass

    print("\n✅  Endpoint deleted — billing stopped.\n")


def _wait_for_inservice(poll_secs: int = 30):
    while True:
        s = _get_status()
        if s == "InService":
            print("✅  Endpoint is InService!")
            return
        if s == "Failed":
            raise RuntimeError("Endpoint failed to start.")
        print(f"   Status: {s} — waiting...")
        time.sleep(poll_secs)


# ─────────────────────────────────────────────────────────────────────────────
#  Auto-delete timer
# ─────────────────────────────────────────────────────────────────────────────

def _schedule_auto_delete(hours: float):
    seconds = int(hours * 3600)
    mins    = int(hours * 60)

    print(f"\n⏰  Auto-delete scheduled in {mins} minutes.")
    print(f"   Endpoint will shut down automatically at that time.\n")

    def _auto_delete_worker():
        time.sleep(seconds)
        print(f"\n⏰  Auto-delete timer fired after {mins} minutes.")
        cmd_stop()

    t = threading.Thread(target=_auto_delete_worker, daemon=False, name="auto-delete")
    t.start()

    # Print a live countdown every 10 minutes so you know it's still running
    def _countdown_worker():
        remaining = seconds
        interval  = 600  # print every 10 min
        while remaining > 0:
            time.sleep(min(interval, remaining))
            remaining -= interval
            if remaining > 0:
                print(f"   ⏰  Auto-delete in {int(remaining / 60)} min...")

    threading.Thread(target=_countdown_worker, daemon=True, name="countdown").start()


# ─────────────────────────────────────────────────────────────────────────────
#  Entry point
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Manage GIST SageMaker endpoint (start / stop / status)"
    )
    parser.add_argument(
        "command",
        choices=["start", "stop", "status"],
        help="Action to perform",
    )
    parser.add_argument(
        "--auto-delete",
        type=float,
        default=0.0,
        metavar="HOURS",
        help="Auto-delete endpoint after N hours (e.g. --auto-delete 2)",
    )
    args = parser.parse_args()

    if args.command == "status":
        cmd_status()
    elif args.command == "start":
        cmd_start(auto_delete_hours=args.auto_delete)
    elif args.command == "stop":
        cmd_stop()


# ─────────────────────────────────────────────────────────────────────────────
#  Context manager — used by the pipeline
#  Starts endpoint → runs your code → deletes endpoint immediately when done
# ─────────────────────────────────────────────────────────────────────────────

from contextlib import contextmanager

@contextmanager
def endpoint_session():
    """
    Use this in the pipeline so the endpoint is deleted the moment
    image generation is done — even if an error occurs.

    Example:
        from src.image.manage_endpoint import endpoint_session

        with endpoint_session():
            generate_comics()   # endpoint alive only during this block
        # endpoint is already deleted here ✅
    """
    print("\n🚀  Starting SageMaker endpoint for this session...")
    cmd_start()
    try:
        yield   # pipeline runs here
    finally:
        print("\n🗑️  Generation done — deleting endpoint immediately to stop billing...")
        cmd_stop()
        print("✅  Endpoint deleted. No further costs.\n")
