"""AdminClient: thin Python wrapper over the /v1/admin/* HTTP surface.

Use this for programmatic admin against a running `muse serve`. For
in-process usage (no HTTP), import the operations module directly.

Token resolution:
  1. constructor `token=` arg
  2. admin.token (MUSE_ADMIN_TOKEN env var or config.yaml)
  3. None (every call will 503 since the server requires a token)
The token is stripped, as the server strips its own copy, and an empty
result counts as None.

Model and job ids are percent-encoded into the URL path, so ids holding
`/`, `?`, `#` or `%` reach the route intact.

Server resolution:
  1. constructor `base_url=` arg
  2. MUSE_SERVER env var
  3. http://localhost:8000

The `wait` helper polls `/jobs/{id}` until the job lands in done/failed.
"""
from __future__ import annotations

import time
from typing import Any
from urllib.parse import quote

import httpx

from muse.core import config


class AdminClientError(Exception):
    """Raised when an admin call returns a non-2xx response.

    `code` is the OpenAI error envelope's `code` field; `status` is
    the HTTP status. `body` is the raw decoded JSON.
    """

    def __init__(self, status: int, code: str, message: str, body: Any):
        super().__init__(f"{status} {code}: {message}")
        self.status = status
        self.code = code
        self.message = message
        self.body = body


def _extract_error(body: Any) -> dict:
    """Pull the OpenAI-shaped ``{code, message, ...}`` dict out of a body.

    Handles three error-body shapes without assuming ``detail`` is a dict:
      - ``{"error": {...}}``              muse's native envelope
      - ``{"detail": {"error": {...}}}``  FastAPI HTTPException wrapping it
      - anything else (``{"detail": "Not Found"}``, ``{"detail": [ ... ]}``,
        a bare list, ``{"raw": "..."}``) -> ``{}``, so the caller falls back
        to a generic code + the raw response text.

    Guarding each ``.get`` with an isinstance check keeps a string- or
    list-valued ``detail`` from raising ``AttributeError`` (which would
    escape ``_request``'s narrow try/except and mask the real HTTP status).
    """
    if not isinstance(body, dict):
        return {}
    err = body.get("error")
    if isinstance(err, dict):
        return err
    detail = body.get("detail")
    if isinstance(detail, dict) and isinstance(detail.get("error"), dict):
        return detail["error"]
    return {}


def _seg(value: str) -> str:
    """Percent-encode one URL path segment."""
    return quote(str(value), safe="")


class AdminClient:
    """HTTP client for /v1/admin/* admin endpoints."""

    def __init__(
        self,
        base_url: str | None = None,
        token: str | None = None,
        timeout: float = 30.0,
    ):
        self.base_url = (base_url or config.get("client.server_url")).rstrip("/")
        raw_token = token or config.get("admin.token")
        self.token = (raw_token or "").strip() or None
        self._timeout = timeout

    def _headers(self) -> dict:
        if self.token is None:
            return {}
        return {"Authorization": f"Bearer {self.token}"}

    def _request(self, method: str, path: str, **kwargs: Any) -> Any:
        url = f"{self.base_url}{path}"
        # Per-call `timeout` overrides the constructor's default. None
        # means "use the constructor's value." This is the escape hatch
        # for slow operations like warmup, whose cold-load duration
        # (10-60s) routinely exceeds the constructor default of 30s.
        timeout = kwargs.pop("timeout", None)
        if timeout is None:
            timeout = self._timeout
        with httpx.Client(timeout=timeout) as client:
            r = client.request(
                method,
                url,
                headers={**self._headers(), **kwargs.pop("headers", {})},
                **kwargs,
            )
        if r.status_code >= 400:
            try:
                body = r.json()
            except Exception:  # noqa: BLE001
                body = {"raw": r.text}
            err = _extract_error(body)
            code = err.get("code", "http_error")
            message = err.get("message", r.text)
            raise AdminClientError(r.status_code, code, message, body)
        try:
            return r.json()
        except Exception:  # noqa: BLE001
            return {"raw": r.text}

    # Per-model operations

    def enable(self, model_id: str) -> dict:
        return self._request("POST", f"/v1/admin/models/{_seg(model_id)}/enable", json={})

    def disable(self, model_id: str) -> dict:
        return self._request("POST", f"/v1/admin/models/{_seg(model_id)}/disable", json={})

    def warmup(self, model_id: str, *, timeout: float | None = None) -> dict:
        """Pre-load a model via the supervisor's LoadDirector.

        Synchronous on the wire: returns once the director's warmup
        completes (cold load duration: 10-60s for real models, longer
        for video / large diffusion models). Returns {"model_id",
        "worker_port"} on success; raises AdminClientError on 4xx/5xx.

        `timeout` overrides the constructor's default for this call
        only. The default constructor timeout (30s) is too short for
        most cold loads; callers driving warmup should pass a more
        generous value (e.g. 300s) or set timeout via the constructor.
        None means "use the constructor's value."
        """
        return self._request(
            "POST",
            f"/v1/admin/models/{_seg(model_id)}/warmup",
            json={},
            timeout=timeout,
        )

    def probe(
        self,
        model_id: str,
        *,
        no_inference: bool = False,
        device: str | None = None,
    ) -> dict:
        body: dict[str, Any] = {"model_id": model_id, "no_inference": no_inference}
        if device is not None:
            body["device"] = device
        return self._request("POST", "/v1/admin/models/probe", json=body)

    def pull(
        self,
        identifier: str,
        *,
        modality: str | None = None,
        model_id: str | None = None,
        base: str | None = None,
        revision: str | None = None,
        no_probe: bool = False,
    ) -> dict:
        # The identifier travels in the body, so hf://... needs no path
        # encoding. Options are sent only when set, matching `muse pull
        # --modality/--id/--base/--revision/--no-probe`.
        body: dict[str, Any] = {"identifier": identifier}
        if modality is not None:
            body["modality"] = modality
        if model_id is not None:
            body["id"] = model_id
        if base is not None:
            body["base"] = base
        if revision is not None:
            body["revision"] = revision
        if no_probe:
            body["no_probe"] = True
        return self._request("POST", "/v1/admin/models/pull", json=body)

    def release_idle(self) -> dict:
        """Unload every model with no request in flight; returns released/skipped."""
        return self._request("POST", "/v1/admin/models/release-idle", json={})

    def remove(self, model_id: str, *, purge: bool = False) -> dict:
        return self._request(
            "DELETE",
            f"/v1/admin/models/{_seg(model_id)}",
            params={"purge": "true" if purge else "false"},
        )

    # Unified live status (pools, workers, models, recent events)

    def status(self, model: str | None = None, *, recent: int = 5) -> dict:
        params: dict[str, Any] = {"recent": recent}
        if model is not None:
            params["model"] = model
        return self._request("GET", "/status", params=params)

    def restart_worker(self, port: int) -> dict:
        return self._request("POST", f"/v1/admin/workers/{_seg(port)}/restart")

    # Job tracking

    def job(self, job_id: str) -> dict:
        return self._request("GET", f"/v1/admin/jobs/{_seg(job_id)}")

    def jobs(self) -> dict:
        return self._request("GET", "/v1/admin/jobs")

    def wait(
        self,
        job_id: str,
        *,
        timeout: float = 300.0,
        poll: float = 1.0,
    ) -> dict:
        """Block until job is done or failed; return the final job record.

        Raises TimeoutError if the job never reaches a terminal state
        within `timeout` seconds.
        """
        deadline = time.monotonic() + timeout
        while True:
            job = self.job(job_id)
            if job.get("state") in ("done", "failed"):
                return job
            if time.monotonic() >= deadline:
                raise TimeoutError(
                    f"job {job_id} did not finish within {timeout}s "
                    f"(last state: {job.get('state')})"
                )
            time.sleep(poll)
