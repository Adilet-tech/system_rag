import json
from pathlib import Path

from fastapi import APIRouter, Depends, Request
from fastapi.responses import HTMLResponse

from app.api.dependencies import get_document_management_service, get_settings
from app.models.domain_models import DocumentRecord
from app.services.document_management_service import DocumentManagementService

try:
    from fastapi.templating import Jinja2Templates
except Exception:  # pragma: no cover - fallback path when jinja2 is unavailable
    Jinja2Templates = None


router = APIRouter(tags=["ui"])

_TEMPLATES_DIR = Path(__file__).resolve().parents[1] / "templates"
_UI_TEMPLATE_PATH = _TEMPLATES_DIR / "ui.html"
if Jinja2Templates is not None:
    try:
        _templates = Jinja2Templates(directory=str(_TEMPLATES_DIR))
    except AssertionError:  # pragma: no cover - jinja2 missing at runtime
        _templates = None
else:  # pragma: no cover - import path unavailable
    _templates = None


@router.get("/ui", response_class=HTMLResponse)
def demo_ui(
    request: Request,
    settings=Depends(get_settings),
    document_management_service: DocumentManagementService = Depends(
        get_document_management_service
    ),
) -> HTMLResponse:
    documents = document_management_service.list_documents()
    context = {
        "request": request,
        "title": "Kazakh Legal RAG Demo",
        "initial_state_json": _build_initial_state(
            documents=documents,
            debug_retrieval=settings.debug_retrieval,
        ),
    }

    if _templates is not None:
        return _templates.TemplateResponse(
            request,
            "ui.html",
            context,
        )

    return HTMLResponse(
        content=_render_template_fallback(
            template_path=_UI_TEMPLATE_PATH,
            initial_state_json=context["initial_state_json"],
            title=context["title"],
        )
    )


def _build_initial_state(
    documents: list[DocumentRecord],
    debug_retrieval: bool,
) -> str:
    payload = {
        "documents": [document.model_dump(mode="json") for document in documents],
        "debugRetrievalEnabled": debug_retrieval,
    }
    return json.dumps(payload, ensure_ascii=False)


def _render_template_fallback(
    template_path: Path,
    initial_state_json: str,
    title: str,
) -> str:
    html = template_path.read_text(encoding="utf-8")
    html = html.replace("{{ title }}", title)
    html = html.replace(
        "{{ initial_state_json | safe }}",
        initial_state_json,
    )
    return html
