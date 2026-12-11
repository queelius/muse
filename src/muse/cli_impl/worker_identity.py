"""Per-generation worker identity and credentials for gateway requests."""
import hashlib
import hmac

GENERATION_HEADER = "X-Muse-Worker-Generation"
ACCESS_HEADER = "X-Muse-Worker-Access"


def generation_id(control_token: str) -> str:
    return hashlib.sha256(control_token.encode()).hexdigest()


def access_token(control_token: str) -> str:
    """Derive an inference credential that cannot authorize lifecycle commands."""
    return hmac.new(control_token.encode(), b"muse-worker-inference-v1", hashlib.sha256).hexdigest()
