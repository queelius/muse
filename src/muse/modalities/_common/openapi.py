"""OpenAPI metadata for routes that can return files or streams."""
from __future__ import annotations


def media_responses(
    description: str, *, binary: tuple[str, ...] = (), text: tuple[str, ...] = (),
) -> dict:
    """Add media types to a successful response.

    FastAPI keeps JSON as an alternative unless the route also sets
    `response_class=Response` for a media-only endpoint.
    """
    content = {
        mime: {"schema": {"type": "string", "format": "binary"}} for mime in binary
    }
    content.update({mime: {"schema": {"type": "string"}} for mime in text})
    return {200: {"description": description, "content": content}}
