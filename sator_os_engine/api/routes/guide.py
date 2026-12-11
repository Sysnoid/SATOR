"""Read-only HTTP representation of the canonical study guide."""

from __future__ import annotations

from fastapi import APIRouter, Depends, Request
from fastapi.responses import PlainTextResponse

from ...study_guide import get_sator_guide, openapi_link
from ..deps import rate_limit

router = APIRouter()


class MarkdownResponse(PlainTextResponse):
    """Markdown body. The class media type is what OpenAPI advertises."""

    media_type = "text/markdown"


@router.get("/guide", response_class=MarkdownResponse)
def read_study_guide(request: Request, api_key: str = Depends(rate_limit)) -> MarkdownResponse:
    """Return the study guide used by a local MCP host."""
    del api_key
    root_path = str(request.scope.get("root_path", ""))
    return MarkdownResponse(get_sator_guide(), headers={"Link": openapi_link(root_path)})
