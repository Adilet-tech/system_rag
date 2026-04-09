import time

from fastapi import APIRouter, Depends, Request

from app.api.dependencies import (
    get_language_service,
    get_llm_service,
    get_retrieval_service,
    get_settings,
)
from app.core.exceptions import BadRequestError
from app.core.logging import get_logger, log_event
from app.models.api_models import AskRequest, AskResponse, AskDebugInfo
from app.services.language_service import LanguageService
from app.services.legal_citation_validator import LegalCitationValidator
from app.services.legal_kazakh_normalizer import LegalKazakhNormalizer
from app.services.llm_service import LLMService
from app.services.retrieval_service import RetrievalService

router = APIRouter(tags=["ask"])
logger = get_logger(__name__)
citation_validator = LegalCitationValidator()


@router.post("/ask", response_model=AskResponse, response_model_exclude_none=True)
async def ask_question(
    payload: AskRequest,
    request: Request,
    settings=Depends(get_settings),
    language_service: LanguageService = Depends(get_language_service),
    retrieval_service: RetrievalService = Depends(get_retrieval_service),
    llm_service: LLMService = Depends(get_llm_service),
) -> AskResponse:
    request_id = request.state.request_id
    question = payload.question.strip()

    if not question:
        raise BadRequestError("Сұрақ бос болмауы керек.")

    if len(question) > settings.question_max_chars:
        raise BadRequestError(
            f"Сұрақ тым ұзын. Ең көбі {settings.question_max_chars} таңба рұқсат етіледі."
        )

    log_event(logger, "info", "ask_started", question=question)
    started = time.perf_counter()

    language_check = language_service.evaluate_question(question)
    if not language_check.is_allowed:
        raise BadRequestError("Сұрақты қазақ тілінде жіберіңіз.")

    retrieval_result = retrieval_service.retrieve(question)

    if retrieval_result.context:
        answer = llm_service.generate_answer(
            question=question,
            context=retrieval_result.context,
            prompt_mode=retrieval_result.prompt_mode,
        )
        answer = citation_validator.validate_and_fix_citations(
            answer=answer,
            matched_article_numbers=retrieval_result.matched_article_numbers,
        )
        # Normalize legal Kazakh language quality
        answer = LegalKazakhNormalizer.normalize(answer)
        answer = LegalKazakhNormalizer.fix_conclusion(answer)
    else:
        answer = settings.no_answer_text

    debug = None
    if settings.debug_retrieval:
        debug = AskDebugInfo(
            language_detected=language_check.detected_language,
            intent=retrieval_result.intent,
            retrieval_strategy=retrieval_result.retrieval_strategy,
            evidence_status=retrieval_result.evidence_status,
            extracted_article_numbers=retrieval_result.article_numbers,
            matched_article_numbers=retrieval_result.matched_article_numbers,
            retrieved_chunks=[chunk.text for chunk in retrieval_result.parent_chunks],
            retrieved_leaf_chunks=[
                chunk.text for chunk in retrieval_result.leaf_chunks
            ],
            merged_parent_chunks=[
                chunk.text for chunk in retrieval_result.parent_chunks
            ],
            scores=[chunk.score for chunk in retrieval_result.parent_chunks],
            model=settings.llm_model,
        )

    latency_ms = round((time.perf_counter() - started) * 1000, 2)
    log_event(
        logger,
        "info",
        "ask_completed",
        question=question,
        detected_language=language_check.detected_language,
        source_ids=retrieval_result.sources,
        response_latency_ms=latency_ms,
        model_name=settings.llm_model,
    )

    return AskResponse(
        answer=answer,
        sources=retrieval_result.sources,
        request_id=request_id,
        debug=debug,
    )
