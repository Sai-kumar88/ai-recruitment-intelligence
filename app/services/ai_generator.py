"""Async NVIDIA AI service for generating and refining work descriptions."""

import json
import logging
import re
import time
from typing import Any, Optional

import httpx

from app.config import Settings
from app.schemas import (
    AIAction,
    ExistingContent,
    ResponseStatus,
    TargetField,
    WorkDescriptionRequest,
    WorkDescriptionResponse,
)
from app.services.prompt_builder import PromptBuilder

logger = logging.getLogger(__name__)

_DEFAULT_OUT_OF_SCOPE_MESSAGE = (
    "This assistant is dedicated exclusively to recruitment job descriptions. "
    "I cannot answer unrelated or general questions—please provide a valid job "
    "Department, Designation, or recruitment-related update for Nature of Work "
    "and Scope of Work."
)

_CODE_FENCE_RE = re.compile(r"^```(?:json)?\s*|\s*```$", re.IGNORECASE)
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+|\n+")
_LEADING_BULLET_RE = re.compile(r"^(?:[-*•]+|\d+[.)])\s*")
_NON_ALNUM_RE = re.compile(r"[^a-z0-9\s]")


class AIServiceError(Exception):
    """Raised when the upstream NVIDIA AI service fails or returns unusable output."""

    def __init__(
        self,
        message: str,
        status_code: int = 502,
        code: str = "ai_service_error",
    ) -> None:
        super().__init__(message)
        self.message = message
        self.status_code = status_code
        self.code = code


class AIResponseFormatError(AIServiceError):
    """Raised when the AI response cannot be parsed into the expected JSON contract."""

    def __init__(self, message: str = "AI service returned an invalid response format.") -> None:
        super().__init__(message=message, status_code=502, code="invalid_ai_response")


def _normalize_sentence(sentence: str) -> str:
    """Normalize a sentence for deterministic duplicate comparison."""
    stripped = _LEADING_BULLET_RE.sub("", sentence.strip().lower())
    alnum_only = _NON_ALNUM_RE.sub("", stripped)
    return re.sub(r"\s+", " ", alnum_only).strip()


def _is_too_similar_for_regenerate(old_text: str, new_text: str) -> bool:
    """Detect when a regenerated response only tweaks a couple words instead of rewriting freshly."""
    old_words = _normalize_sentence(old_text).split()
    new_words = _normalize_sentence(new_text).split()
    if not old_words or not new_words:
        return False
    if old_words[:5] == new_words[:5]:
        return True
    old_set, new_set = set(old_words), set(new_words)
    overlap = len(old_set & new_set) / max(len(old_set | new_set), 1)
    return overlap > 0.72


def _word_overlap_ratio(first: str, second: str) -> float:
    """Compute Jaccard word overlap between two normalized segments."""
    w1 = set(_normalize_sentence(first).split())
    w2 = set(_normalize_sentence(second).split())
    if not w1 or not w2:
        return 0.0
    return len(w1 & w2) / max(len(w1 | w2), 1)


def _append_preserving_existing(
    existing_text: str,
    generated_text: str,
    is_scope: bool,
) -> str:
    """Preserve previously generated content intact and append only newly added points."""
    existing_clean = existing_text.strip()
    generated_clean = generated_text.strip()
    if not existing_clean:
        return generated_clean
    if not generated_clean:
        return existing_clean
    if generated_clean.startswith(existing_clean):
        return generated_clean

    old_segments = _split_segments(existing_clean)
    new_segments = _split_segments(generated_clean)
    old_norms = {_normalize_sentence(seg) for seg in old_segments if _normalize_sentence(seg)}

    added_segments: list[str] = []
    seen_added: set[str] = set()
    for seg in new_segments:
        norm = _normalize_sentence(seg)
        if not norm or norm in old_norms or norm in seen_added:
            continue
        if any(_word_overlap_ratio(seg, old_seg) >= 0.55 for old_seg in old_segments):
            continue
        if is_scope and not _LEADING_BULLET_RE.match(seg):
            if seg.endswith(":"):
                continue
            seg = f"- {seg}"
        seen_added.add(norm)
        added_segments.append(seg)

    if not added_segments:
        return existing_clean

    separator = "\n" if is_scope else "\n\n"
    return f"{existing_clean}{separator}{separator.join(added_segments)}"


def _split_segments(text: str) -> list[str]:
    """Split text into sentence/line segments while preserving bullet lines."""
    segments: list[str] = []
    for line in text.splitlines():
        cleaned_line = line.strip()
        if not cleaned_line:
            continue
        if _LEADING_BULLET_RE.match(cleaned_line):
            segments.append(cleaned_line)
            continue
        for part in re.split(r"(?<=[.!?])\s+", cleaned_line):
            part_clean = part.strip()
            if part_clean:
                segments.append(part_clean)
    return segments


def _remove_duplicates(text: str, seen_normalized: set[str]) -> str:
    """Filter out sentences already seen while maintaining readable formatting."""
    kept_lines: list[str] = []
    for raw_line in text.splitlines():
        stripped_line = raw_line.strip()
        if not stripped_line:
            if kept_lines and kept_lines[-1] != "":
                kept_lines.append("")
            continue

        if _LEADING_BULLET_RE.match(stripped_line):
            norm = _normalize_sentence(stripped_line)
            if norm and norm not in seen_normalized:
                seen_normalized.add(norm)
                kept_lines.append(stripped_line)
            continue

        kept_sentences: list[str] = []
        for sentence in _SENTENCE_SPLIT_RE.split(stripped_line):
            part = sentence.strip()
            if not part:
                continue
            norm = _normalize_sentence(part)
            if norm and norm not in seen_normalized:
                seen_normalized.add(norm)
                kept_sentences.append(part)
        if kept_sentences:
            kept_lines.append(" ".join(kept_sentences))

    return "\n".join(kept_lines).strip()


def deduplicate_work_descriptions(
    nature_of_work: Optional[str],
    scope_of_work: Optional[str],
    target_field: TargetField,
) -> tuple[Optional[str], Optional[str]]:
    """Remove duplicate sentences within and across fields without altering unselected fields."""
    if target_field == TargetField.NATURE_OF_WORK:
        seen = (
            {_normalize_sentence(s) for s in _split_segments(scope_of_work) if _normalize_sentence(s)}
            if scope_of_work
            else set()
        )
        cleaned_nature = _remove_duplicates(nature_of_work, seen) if nature_of_work else None
        return (cleaned_nature or None), scope_of_work

    if target_field == TargetField.SCOPE_OF_WORK:
        seen = (
            {_normalize_sentence(s) for s in _split_segments(nature_of_work) if _normalize_sentence(s)}
            if nature_of_work
            else set()
        )
        cleaned_scope = _remove_duplicates(scope_of_work, seen) if scope_of_work else None
        return nature_of_work, (cleaned_scope or None)

    seen_both: set[str] = set()
    cleaned_nature = _remove_duplicates(nature_of_work, seen_both) if nature_of_work else None
    cleaned_scope = _remove_duplicates(scope_of_work, seen_both) if scope_of_work else None
    return (cleaned_nature or None), (cleaned_scope or None)


def _extract_json_payload(raw_content: str) -> dict[str, Any]:
    """Parse JSON from model text output, stripping optional markdown code fences."""
    cleaned = raw_content.strip()
    cleaned = _CODE_FENCE_RE.sub("", cleaned).strip()

    def _loads_lenient(text: str) -> dict[str, Any]:
        try:
            return json.loads(text)
        except json.JSONDecodeError:
            return json.loads(text, strict=False)

    try:
        parsed = _loads_lenient(cleaned)
    except json.JSONDecodeError:
        start = cleaned.find("{")
        end = cleaned.rfind("}")
        if start == -1 or end == -1 or end <= start:
            raise AIResponseFormatError("AI output did not contain a valid JSON object.")
        try:
            parsed = _loads_lenient(cleaned[start : end + 1])
        except json.JSONDecodeError as exc:
            raise AIResponseFormatError("AI output contained malformed JSON.") from exc

    if not isinstance(parsed, dict):
        raise AIResponseFormatError("AI output JSON root must be an object.")
    return parsed


def _optional_clean_str(value: Any) -> Optional[str]:
    if value is None:
        return None
    if not isinstance(value, str):
        raise AIResponseFormatError("Expected string value in AI JSON response.")
    cleaned = value.strip()
    return cleaned if cleaned else None


class WorkDescriptionGenerator:
    """Coordinates prompt building, NVIDIA API calls, validation, and field isolation."""

    def __init__(
        self,
        settings: Settings,
        http_client: httpx.AsyncClient,
        prompt_builder: Optional[PromptBuilder] = None,
    ) -> None:
        self._settings = settings
        self._http_client = http_client
        self._prompt_builder = prompt_builder or PromptBuilder()

    async def process(self, request: WorkDescriptionRequest) -> WorkDescriptionResponse:
        """Execute an AI work description action and return a reviewable structured response."""
        effective_action = request.effective_action()
        effective_target = request.effective_target_field()

        missing_precheck = self._check_essential_context(request)
        if missing_precheck:
            missing_msg = (
                "When using 'Other', please also provide a Designation or Additional Information describing the role."
                if missing_precheck == ["designation or additional_information"]
                else "Please provide a department or designation."
            )
            return WorkDescriptionResponse(
                status=ResponseStatus.NEEDS_MORE_INFO,
                action=effective_action,
                target_field=effective_target,
                nature_of_work=request.existing_content.nature_of_work,
                scope_of_work=request.existing_content.scope_of_work,
                missing_details=missing_precheck,
                message=missing_msg,
                requires_approval=True,
                model=self._settings.nvidia_model_name,
            )

        if self._settings.recruitment_scope_check_enabled:
            is_recruitment, check_message = await self._verify_recruitment_scope(request)
            if not is_recruitment:
                logger.info(
                    "Rejected non-recruitment request action=%s target_field=%s",
                    effective_action.value,
                    effective_target.value,
                )
                return self._build_out_of_scope_response(request, check_message)

        messages = self._prompt_builder.build_messages(request)
        temperature = self._resolve_temperature(effective_action)
        raw_text = await self._call_nvidia_chat_completion(
            system_prompt=messages.system,
            user_prompt=messages.user,
            temperature=temperature,
        )
        parsed = _extract_json_payload(raw_text)
        result = self._build_validated_response(request=request, parsed=parsed)

        # If the user gave valid recruitment context and the model still asked questions, retry once directly.
        if result.status == ResponseStatus.NEEDS_MORE_INFO and (
            request.job_details.has_any_role_input() or request.additional_information
        ):
            retry_prompt = (
                f"{messages.user}\n\n"
                "IMPORTANT: Do NOT ask questions. Generate or modify the requested field(s) directly "
                "using the provided department, designation, and additional information."
            )
            retry_raw = await self._call_nvidia_chat_completion(
                system_prompt=messages.system,
                user_prompt=retry_prompt,
                temperature=min(round(temperature + 0.15, 2), 0.7),
            )
            retry_parsed = _extract_json_payload(retry_raw)
            result = self._build_validated_response(request=request, parsed=retry_parsed)

        # If action requires rewriting/expanding/modifying existing text but the model copied it, retry cleanly.
        retry_reason = self._check_action_change_needed(request, result)
        if retry_reason:
            logger.info(
                "Retrying action=%s target_field=%s because output needed stronger change (%s)",
                effective_action.value,
                effective_target.value,
                retry_reason,
            )
            if effective_action == AIAction.CUSTOM_INSTRUCTIONS:
                correction_tail = (
                    "Keep all existing paragraphs and bullets in <existing_content> intact and APPEND "
                    "new grammar-corrected sentence(s) / '- ' bullet(s) reflecting <additional_information>."
                )
            elif effective_action == AIAction.REGENERATE:
                correction_tail = (
                    "Start 'nature_of_work' with a fresh purpose-led phrase (e.g., 'Focused on...', "
                    "'Driving...', or 'Operating within...') instead of starting with the Designation name, "
                    "and rewrite all bullets using new active verbs and distinct phrasing specific to the role."
                )
            else:
                correction_tail = (
                    "Substantially expand or improve <existing_content> using fresh, clear phrasing "
                    "specific to the Designation in <role_details>."
                )
            change_prompt = f"{messages.user}\n\nCRITICAL CORRECTION: {retry_reason} {correction_tail}"
            retry_raw = await self._call_nvidia_chat_completion(
                system_prompt=messages.system,
                user_prompt=change_prompt,
                temperature=0.9 if effective_action == AIAction.REGENERATE else 0.7,
            )
            retry_parsed = _extract_json_payload(retry_raw)
            result = self._build_validated_response(request=request, parsed=retry_parsed)

        return result

    def _check_action_change_needed(
        self,
        request: WorkDescriptionRequest,
        result: WorkDescriptionResponse,
    ) -> Optional[str]:
        """Return a correction reason if regenerate/elaborate/improve copied existing text without changing it."""
        if result.status != ResponseStatus.SUCCESS:
            return None

        action = request.effective_action()
        if action not in (
            AIAction.REGENERATE,
            AIAction.ELABORATE,
            AIAction.IMPROVE,
            AIAction.CUSTOM_INSTRUCTIONS,
        ):
            return None

        target = request.effective_target_field()
        checks: list[tuple[str, Optional[str], Optional[str]]] = []
        if target in (TargetField.NATURE_OF_WORK, TargetField.BOTH):
            checks.append(("nature_of_work", request.existing_content.nature_of_work, result.nature_of_work))
        if target in (TargetField.SCOPE_OF_WORK, TargetField.BOTH):
            checks.append(("scope_of_work", request.existing_content.scope_of_work, result.scope_of_work))

        for field_name, old_val, new_val in checks:
            if not old_val or not new_val:
                continue
            if _normalize_sentence(old_val) == _normalize_sentence(new_val):
                return f"Your previous '{field_name}' copied <existing_content> almost word-for-word."
            if action == AIAction.REGENERATE and _is_too_similar_for_regenerate(old_val, new_val):
                return (
                    f"Your previous '{field_name}' reused too much wording/opening phrasing from <existing_content>. "
                    "Start with a totally different opening sentence and fresh structure."
                )
            if action == AIAction.ELABORATE:
                min_growth = 30 if field_name == "nature_of_work" else 40
                if len(new_val.strip()) <= len(old_val.strip()) + min_growth:
                    return (
                        f"Your previous '{field_name}' was not sufficiently elaborated. "
                        "Add detailed designation-specific points and expand the content noticeably."
                    )
        return None

    async def _verify_recruitment_scope(self, request: WorkDescriptionRequest) -> tuple[bool, str]:
        """Cross-check inputs with the AI model to ensure the request is strictly recruitment-related."""
        check_messages = self._prompt_builder.build_cross_check_messages(request)
        raw_check = await self._call_nvidia_chat_completion(
            system_prompt=check_messages.system,
            user_prompt=check_messages.user,
            temperature=0.0,
            max_tokens=self._settings.nvidia_scope_check_max_tokens,
        )
        parsed = _extract_json_payload(raw_check)
        raw_flag = parsed.get("is_recruitment_related")
        if isinstance(raw_flag, bool):
            is_recruitment = raw_flag
        elif isinstance(raw_flag, str):
            is_recruitment = raw_flag.strip().lower() == "true"
        else:
            raise AIResponseFormatError("Cross-check response missing 'is_recruitment_related' flag.")

        message = _optional_clean_str(parsed.get("message")) or _DEFAULT_OUT_OF_SCOPE_MESSAGE
        return is_recruitment, message

    def _build_out_of_scope_response(
        self,
        request: WorkDescriptionRequest,
        message: Optional[str],
    ) -> WorkDescriptionResponse:
        """Build a standardized refusal payload without answering unrelated questions."""
        return WorkDescriptionResponse(
            status=ResponseStatus.OUT_OF_SCOPE,
            action=request.effective_action(),
            target_field=request.effective_target_field(),
            nature_of_work=request.existing_content.nature_of_work,
            scope_of_work=request.existing_content.scope_of_work,
            missing_details=[],
            message=_optional_clean_str(message) or _DEFAULT_OUT_OF_SCOPE_MESSAGE,
            requires_approval=True,
            model=self._settings.nvidia_model_name,
        )

    def _check_essential_context(self, request: WorkDescriptionRequest) -> list[str]:
        """Verify at least department, designation, or existing/additional context is present."""
        effective_action = request.effective_action()
        effective_target = request.effective_target_field()

        if effective_action in (AIAction.ELABORATE, AIAction.IMPROVE):
            return []

        if effective_action == AIAction.REGENERATE:
            has_selected_existing = (
                (
                    effective_target == TargetField.NATURE_OF_WORK
                    and bool(request.existing_content.nature_of_work)
                )
                or (
                    effective_target == TargetField.SCOPE_OF_WORK
                    and bool(request.existing_content.scope_of_work)
                )
                or (
                    effective_target == TargetField.BOTH
                    and bool(
                        request.existing_content.nature_of_work
                        or request.existing_content.scope_of_work
                    )
                )
            )
            if has_selected_existing:
                return []

        if request.additional_information:
            return []

        dept_is_other = (request.job_details.department or "").strip().lower() == "other"
        desig_is_other = (request.job_details.designation or "").strip().lower() == "other"
        has_existing_any = bool(
            request.existing_content.nature_of_work or request.existing_content.scope_of_work
        )

        if dept_is_other or desig_is_other:
            has_other_side = (
                bool(request.job_details.designation and not desig_is_other)
                or bool(request.job_details.department and not dept_is_other)
                or has_existing_any
            )
            if has_other_side:
                return []
            return ["designation or additional_information"]

        if request.job_details.has_any_role_input():
            return []

        return ["department", "designation"]

    def _resolve_temperature(self, action: AIAction) -> float:
        base = self._settings.nvidia_temperature
        if action == AIAction.REGENERATE:
            return min(round(base + 0.45, 2), 0.9)
        if action == AIAction.ELABORATE:
            return min(round(base + 0.15, 2), 0.65)
        if action in (AIAction.IMPROVE, AIAction.CUSTOM_INSTRUCTIONS):
            return min(round(base + 0.1, 2), 0.55)
        return base

    async def _call_nvidia_chat_completion(
        self,
        system_prompt: str,
        user_prompt: str,
        temperature: float,
        max_tokens: Optional[int] = None,
    ) -> str:
        """Send an async chat completion request to NVIDIA NIM API."""
        api_key = self._settings.get_nvidia_api_key()
        endpoint = f"{self._settings.nvidia_api_base_url.rstrip('/')}/chat/completions"
        payload = {
            "model": self._settings.nvidia_model_name,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "temperature": temperature,
            "max_tokens": max_tokens or self._settings.nvidia_max_tokens,
            "chat_template_kwargs": {
                "enable_thinking": self._settings.nvidia_enable_thinking
            },
        }
        headers = {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
            "Accept": "application/json",
        }

        started = time.perf_counter()
        try:
            response = await self._http_client.post(
                endpoint,
                json=payload,
                headers=headers,
                timeout=self._settings.nvidia_timeout_seconds,
            )
            response.raise_for_status()
        except httpx.TimeoutException as exc:
            logger.warning("NVIDIA API request timed out after %.2fs", self._settings.nvidia_timeout_seconds)
            raise AIServiceError(
                "The AI service timed out while processing your request. Please try again.",
                status_code=504,
                code="ai_timeout",
            ) from exc
        except httpx.HTTPStatusError as exc:
            upstream_status = exc.response.status_code
            logger.error("NVIDIA API returned HTTP status %s", upstream_status)
            if upstream_status in (401, 403):
                raise AIServiceError(
                    "NVIDIA API authentication failed. Please verify your configured API key.",
                    status_code=502,
                    code="ai_auth_error",
                ) from exc
            if upstream_status == 429:
                raise AIServiceError(
                    "AI service rate limit exceeded. Please retry shortly.",
                    status_code=503,
                    code="ai_rate_limited",
                ) from exc
            raise AIServiceError(
                "Upstream AI service failed to process the request.",
                status_code=502,
                code="ai_upstream_error",
            ) from exc
        except httpx.RequestError as exc:
            logger.error("Network error while calling NVIDIA API: %s", type(exc).__name__)
            raise AIServiceError(
                "Unable to reach the AI service. Please try again later.",
                status_code=503,
                code="ai_connection_error",
            ) from exc

        elapsed_ms = (time.perf_counter() - started) * 1000.0
        logger.info(
            "NVIDIA API completion succeeded model=%s latency_ms=%.1f",
            self._settings.nvidia_model_name,
            elapsed_ms,
        )

        try:
            data = response.json()
            content = data["choices"][0]["message"]["content"]
        except (ValueError, KeyError, IndexError, TypeError) as exc:
            raise AIResponseFormatError("Unexpected payload structure from NVIDIA API.") from exc

        if not isinstance(content, str) or not content.strip():
            raise AIResponseFormatError("NVIDIA API returned empty message content.")
        return content

    def _finalize_work_fields(
        self,
        action: AIAction,
        target_field: TargetField,
        existing_content: ExistingContent,
        parsed: dict[str, Any],
    ) -> tuple[Optional[str], Optional[str]]:
        """Apply strict field isolation, deduplication, and append-only preservation for custom updates."""
        update_nature = target_field in (TargetField.NATURE_OF_WORK, TargetField.BOTH)
        update_scope = target_field in (TargetField.SCOPE_OF_WORK, TargetField.BOTH)

        nature_value = (
            _optional_clean_str(parsed.get("nature_of_work"))
            if update_nature
            else existing_content.nature_of_work
        )
        scope_value = (
            _optional_clean_str(parsed.get("scope_of_work"))
            if update_scope
            else existing_content.scope_of_work
        )

        if update_nature and not nature_value:
            raise AIResponseFormatError("AI response did not include 'nature_of_work'.")
        if update_scope and not scope_value:
            raise AIResponseFormatError("AI response did not include 'scope_of_work'.")

        nature_value, scope_value = deduplicate_work_descriptions(
            nature_of_work=nature_value,
            scope_of_work=scope_value,
            target_field=target_field,
        )

        if action == AIAction.CUSTOM_INSTRUCTIONS:
            if update_nature and existing_content.nature_of_work and nature_value:
                nature_value = _append_preserving_existing(
                    existing_content.nature_of_work,
                    nature_value,
                    is_scope=False,
                )
            if update_scope and existing_content.scope_of_work and scope_value:
                scope_value = _append_preserving_existing(
                    existing_content.scope_of_work,
                    scope_value,
                    is_scope=True,
                )

        if update_nature and not nature_value:
            raise AIResponseFormatError("Generated 'nature_of_work' lacked unique content.")
        if update_scope and not scope_value:
            raise AIResponseFormatError("Generated 'scope_of_work' lacked unique content.")

        return nature_value, scope_value

    def _build_validated_response(
        self,
        request: WorkDescriptionRequest,
        parsed: dict[str, Any],
    ) -> WorkDescriptionResponse:
        """Enforce response contract, field isolation, and anti-duplication."""
        effective_action = request.effective_action()
        effective_target = request.effective_target_field()

        raw_status = str(parsed.get("status", "")).strip().lower()
        if raw_status == ResponseStatus.OUT_OF_SCOPE.value:
            return self._build_out_of_scope_response(
                request,
                _optional_clean_str(parsed.get("message")),
            )

        if raw_status == ResponseStatus.NEEDS_MORE_INFO.value:
            raw_missing = parsed.get("missing_details") or []
            if not isinstance(raw_missing, list):
                raw_missing = [str(raw_missing)]
            missing_details = [str(item).strip() for item in raw_missing if str(item).strip()]
            message = _optional_clean_str(parsed.get("message")) or (
                "Please share a department or designation to generate descriptions."
            )
            return WorkDescriptionResponse(
                status=ResponseStatus.NEEDS_MORE_INFO,
                action=effective_action,
                target_field=effective_target,
                nature_of_work=request.existing_content.nature_of_work,
                scope_of_work=request.existing_content.scope_of_work,
                missing_details=missing_details or ["department or designation"],
                message=message,
                requires_approval=True,
                model=self._settings.nvidia_model_name,
            )

        if raw_status not in ("", ResponseStatus.SUCCESS.value):
            raise AIResponseFormatError("AI response contained an unrecognized status value.")

        nature_value, scope_value = self._finalize_work_fields(
            action=effective_action,
            target_field=effective_target,
            existing_content=request.existing_content,
            parsed=parsed,
        )
        message = _optional_clean_str(parsed.get("message")) or (
            "Generated successfully for review."
        )
        return WorkDescriptionResponse(
            status=ResponseStatus.SUCCESS,
            action=effective_action,
            target_field=effective_target,
            nature_of_work=nature_value,
            scope_of_work=scope_value,
            missing_details=[],
            message=message,
            requires_approval=True,
            model=self._settings.nvidia_model_name,
        )
