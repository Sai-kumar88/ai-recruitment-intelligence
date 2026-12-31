"""Unit tests for the Work Description Generator service."""

import json
import logging
from typing import Any, Callable

from fastapi.testclient import TestClient
import httpx
from pydantic import SecretStr

from app.config import SensitiveDataFilter, Settings, get_settings
from app.main import create_app
from app.routes.work_description import get_http_client
from app.schemas import (
    AIAction,
    AddInfoTarget,
    JobDetails,
    TargetField,
    WorkDescriptionRequest,
)
from app.services.ai_generator import deduplicate_work_descriptions
from app.services.prompt_builder import PromptBuilder


def _make_settings(
    api_key: str = "nvapi-test-secret-key",
    recruitment_scope_check_enabled: bool = False,
) -> Settings:
    return Settings(
        nvidia_api_key=SecretStr(api_key) if api_key else None,
        nvidia_api_base_url="https://integrate.api.nvidia.com/v1",
        nvidia_model_name="nvidia/nemotron-3.5-lightning-30b-a3b",
        nvidia_timeout_seconds=10.0,
        nvidia_max_tokens=2048,
        nvidia_temperature=0.35,
        recruitment_scope_check_enabled=recruitment_scope_check_enabled,
    )


def _sample_job_details() -> dict[str, Any]:
    return {
        "department": "Software",
        "designation": "Backend Engineer",
    }


def _build_test_client(
    handler: Callable[[httpx.Request], httpx.Response],
    settings: Settings | None = None,
) -> tuple[TestClient, list[dict[str, Any]]]:
    captured_requests: list[dict[str, Any]] = []

    def wrapped_handler(request: httpx.Request) -> httpx.Response:
        if request.content:
            captured_requests.append(json.loads(request.content.decode("utf-8")))
        return handler(request)

    transport = httpx.MockTransport(wrapped_handler)
    mock_http_client = httpx.AsyncClient(transport=transport)

    test_app = create_app()
    effective_settings = settings or _make_settings()
    test_app.dependency_overrides[get_settings] = lambda: effective_settings
    test_app.dependency_overrides[get_http_client] = lambda: mock_http_client

    return TestClient(test_app), captured_requests


def _nvidia_ok_response(payload: dict[str, Any]) -> httpx.Response:
    return httpx.Response(
        status_code=200,
        json={
            "choices": [
                {
                    "message": {
                        "role": "assistant",
                        "content": json.dumps(payload),
                    }
                }
            ]
        },
    )


def test_generate_both_fields_success() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return _nvidia_ok_response(
            {
                "status": "success",
                "nature_of_work": (
                    "Works as a Backend Engineer in the Software department building Python APIs."
                ),
                "scope_of_work": (
                    "- Build and test REST APIs in Python.\n"
                    "- Maintain SQL databases and resolve issues."
                ),
                "missing_details": [],
                "message": "Generated successfully.",
            }
        )

    client, captured = _build_test_client(handler)
    with client:
        resp = client.post(
            "/api/v1/work-descriptions",
            json={
                "action": "generate",
                "target_field": "both",
                "job_details": _sample_job_details(),
            },
        )

    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "success"
    assert body["action"] == "generate"
    assert body["target_field"] == "both"
    assert body["requires_approval"] is True
    assert body["model"] == "nvidia/nemotron-3.5-lightning-30b-a3b"
    assert "Backend Engineer" in body["nature_of_work"]
    assert "REST APIs" in body["scope_of_work"]
    assert captured[0]["model"] == "nvidia/nemotron-3.5-lightning-30b-a3b"


def test_generate_with_only_department_and_designation() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return _nvidia_ok_response(
            {
                "status": "success",
                "nature_of_work": "Builds .NET applications in the Software department.",
                "scope_of_work": "- Write C# code and REST APIs.\n- Maintain SQL databases.",
                "missing_details": [],
                "message": "Generated successfully.",
            }
        )

    client, captured = _build_test_client(handler)
    with client:
        resp = client.post(
            "/api/v1/work-descriptions",
            json={
                "action": "generate",
                "target_field": "both",
                "job_details": {
                    "department": "Software",
                    "designation": ".NET Developer",
                },
            },
        )

    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "success"
    assert ".NET" in body["nature_of_work"]
    assert "C#" in body["scope_of_work"]
    user_prompt = captured[0]["messages"][1]["content"]
    assert "Software" in user_prompt
    assert ".NET Developer" in user_prompt


def test_generate_single_field_only_leaves_other_none() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return _nvidia_ok_response(
            {
                "status": "success",
                "nature_of_work": "Manages software delivery for the Software team.",
                "scope_of_work": "SHOULD_NOT_BE_RETURNED",
                "missing_details": [],
                "message": "Generated Nature of Work.",
            }
        )

    client, _ = _build_test_client(handler)
    with client:
        resp = client.post(
            "/api/v1/work-descriptions",
            json={
                "action": "generate",
                "target_field": "nature_of_work",
                "job_details": {"department": "Software", "designation": "Team Lead"},
            },
        )

    assert resp.status_code == 200
    body = resp.json()
    assert body["nature_of_work"] == "Manages software delivery for the Software team."
    assert body["scope_of_work"] is None


def test_regenerate_selected_field_preserves_other_field() -> None:
    untouched_scope = "- Build C# APIs.\n- Write unit tests."
    old_nature = "Builds backend services."

    def handler(request: httpx.Request) -> httpx.Response:
        return _nvidia_ok_response(
            {
                "status": "success",
                "nature_of_work": "Designs and maintains backend services in the Software team.",
                "scope_of_work": "SHOULD_BE_IGNORED",
                "missing_details": [],
                "message": "Regenerated Nature of Work.",
            }
        )

    client, captured = _build_test_client(handler)
    with client:
        resp = client.post(
            "/api/v1/work-descriptions",
            json={
                "action": "regenerate",
                "target_field": "nature_of_work",
                "job_details": _sample_job_details(),
                "existing_content": {
                    "nature_of_work": old_nature,
                    "scope_of_work": untouched_scope,
                },
            },
        )

    assert resp.status_code == 200
    body = resp.json()
    assert body["nature_of_work"] != old_nature
    assert body["scope_of_work"] == untouched_scope
    assert old_nature in captured[0]["messages"][1]["content"]


def test_regenerate_both_fields_success() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return _nvidia_ok_response(
            {
                "status": "success",
                "nature_of_work": "Builds scalable backend services and APIs in Python.",
                "scope_of_work": "- Architect REST endpoints.\n- Optimize SQL database performance.",
                "missing_details": [],
                "message": "Regenerated both fields.",
            }
        )

    client, _ = _build_test_client(handler)
    with client:
        resp = client.post(
            "/api/v1/work-descriptions",
            json={
                "action": "regenerate",
                "target_field": "both",
                "job_details": _sample_job_details(),
                "existing_content": {
                    "nature_of_work": "Old nature summary.",
                    "scope_of_work": "- Old scope point.",
                },
            },
        )

    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "success"
    assert body["action"] == "regenerate"
    assert body["target_field"] == "both"
    assert "scalable backend services" in body["nature_of_work"]
    assert "Architect REST endpoints" in body["scope_of_work"]


def test_elaborate_expands_scope_and_preserves_nature() -> None:
    untouched_nature = "Builds backend services in Python."
    existing_scope = "Builds APIs and tests."

    def handler(request: httpx.Request) -> httpx.Response:
        return _nvidia_ok_response(
            {
                "status": "success",
                "nature_of_work": None,
                "scope_of_work": (
                    "- Design and maintain REST APIs in Python.\n"
                    "- Write automated unit tests and review code.\n"
                    "- Keep SQL databases running reliably."
                ),
                "missing_details": [],
                "message": "Elaborated Scope of Work.",
            }
        )

    client, _ = _build_test_client(handler)
    with client:
        resp = client.post(
            "/api/v1/work-descriptions",
            json={
                "action": "elaborate",
                "target_field": "scope_of_work",
                "job_details": _sample_job_details(),
                "existing_content": {
                    "nature_of_work": untouched_nature,
                    "scope_of_work": existing_scope,
                },
            },
        )

    assert resp.status_code == 200
    body = resp.json()
    assert body["nature_of_work"] == untouched_nature
    assert len(body["scope_of_work"]) > len(existing_scope)


def test_elaborate_requires_existing_content() -> None:
    client, _ = _build_test_client(lambda _: httpx.Response(200))
    with client:
        resp = client.post(
            "/api/v1/work-descriptions",
            json={
                "action": "elaborate",
                "target_field": "scope_of_work",
                "job_details": _sample_job_details(),
                "existing_content": {"nature_of_work": "Existing nature"},
            },
        )

    assert resp.status_code == 422
    assert "scope_of_work" in resp.json()["detail"]


def test_improve_refines_nature_and_preserves_scope() -> None:
    untouched_scope = "- Build Python APIs."
    draft_nature = "This job do backend api coding."

    def handler(request: httpx.Request) -> httpx.Response:
        return _nvidia_ok_response(
            {
                "status": "success",
                "nature_of_work": "This role builds and maintains Python REST APIs for the Software team.",
                "scope_of_work": None,
                "missing_details": [],
                "message": "Improved Nature of Work.",
            }
        )

    client, _ = _build_test_client(handler)
    with client:
        resp = client.post(
            "/api/v1/work-descriptions",
            json={
                "action": "improve",
                "target_field": "nature_of_work",
                "job_details": _sample_job_details(),
                "existing_content": {
                    "nature_of_work": draft_nature,
                    "scope_of_work": untouched_scope,
                },
            },
        )

    assert resp.status_code == 200
    body = resp.json()
    assert body["scope_of_work"] == untouched_scope
    assert "Python REST APIs" in body["nature_of_work"]


def test_custom_instructions_applied_without_touching_other_field() -> None:
    untouched_nature = "Supports backend engineering."

    def handler(request: httpx.Request) -> httpx.Response:
        return _nvidia_ok_response(
            {
                "status": "success",
                "nature_of_work": None,
                "scope_of_work": "- Build Python APIs.\n- Write unit tests.\n- Maintain SQL queries.",
                "missing_details": [],
                "message": "Updated Scope of Work.",
            }
        )

    client, captured = _build_test_client(handler)
    with client:
        resp = client.post(
            "/api/v1/work-descriptions",
            json={
                "action": "custom_instructions",
                "target_field": "scope_of_work",
                "job_details": _sample_job_details(),
                "existing_content": {"nature_of_work": untouched_nature},
                "additional_information": "Keep points short and clear.",
            },
        )

    assert resp.status_code == 200
    body = resp.json()
    assert body["nature_of_work"] == untouched_nature
    assert "Keep points short and clear." in captured[0]["messages"][1]["content"]


def test_add_info_to_dropdown_modifies_selected_field_only() -> None:
    untouched_nature = "Develops backend APIs in Software."
    existing_scope = "- Build C# APIs.\n- Maintain SQL Server tables."

    def handler(request: httpx.Request) -> httpx.Response:
        return _nvidia_ok_response(
            {
                "status": "success",
                "nature_of_work": None,
                "scope_of_work": (
                    "- Build C# APIs.\n"
                    "- Maintain SQL Server tables.\n"
                    "- Write automated unit tests and handle deployments."
                ),
                "missing_details": [],
                "message": "Added information to Scope of Work.",
            }
        )

    client, captured = _build_test_client(handler)
    with client:
        resp = client.post(
            "/api/v1/work-descriptions?add_info_to=scope_of_work",
            json={
                "job_details": {"department": "Software", "designation": ".NET Developer"},
                "existing_content": {
                    "nature_of_work": untouched_nature,
                    "scope_of_work": existing_scope,
                },
                "additional_information": "Add unit testing and deployment support.",
            },
        )

    assert resp.status_code == 200
    body = resp.json()
    assert body["action"] == AIAction.CUSTOM_INSTRUCTIONS.value
    assert body["target_field"] == TargetField.SCOPE_OF_WORK.value
    assert body["nature_of_work"] == untouched_nature
    assert "deployment" in body["scope_of_work"]
    assert "Add unit testing and deployment support." in captured[0]["messages"][1]["content"]


def test_add_info_or_other_appends_without_replacing_existing_content() -> None:
    existing_nature = "Develops C# APIs in the Software department."
    existing_scope = "- Build C# REST APIs.\n- Maintain SQL Server databases."

    # Even if AI only returns the newly added bullet (dropping existing bullets),
    # backend deterministically preserves all existing bullets and appends the new one.
    def handler(request: httpx.Request) -> httpx.Response:
        return _nvidia_ok_response(
            {
                "status": "success",
                "nature_of_work": None,
                "scope_of_work": "- Manage Docker deployments and mentor junior developers.",
                "missing_details": [],
                "message": "Appended new point to Scope of Work.",
            }
        )

    client, _ = _build_test_client(handler)
    with client:
        resp = client.post(
            "/api/v1/work-descriptions",
            json={
                "action": "other",
                "target_field": "scope_of_work",
                "job_details": {"department": "Software", "designation": ".NET Developer"},
                "existing_content": {
                    "nature_of_work": existing_nature,
                    "scope_of_work": existing_scope,
                },
                "additional_information": "also manage docker deploymnt and mentor junior devloper",
            },
        )

    assert resp.status_code == 200
    body = resp.json()
    assert body["action"] == "custom_instructions"
    assert body["nature_of_work"] == existing_nature
    assert body["scope_of_work"].startswith(existing_scope)
    assert "Manage Docker deployments and mentor junior developers." in body["scope_of_work"]


def test_custom_instructions_requires_non_empty_instructions() -> None:
    client, _ = _build_test_client(lambda _: httpx.Response(200))
    with client:
        resp = client.post(
            "/api/v1/work-descriptions",
            json={
                "action": "custom_instructions",
                "target_field": "scope_of_work",
                "job_details": _sample_job_details(),
                "additional_information": "   ",
            },
        )

    assert resp.status_code == 422


def test_other_only_without_details_returns_needs_more_info() -> None:
    called = False

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal called
        called = True
        return _nvidia_ok_response({})

    client, _ = _build_test_client(handler)
    with client:
        resp = client.post(
            "/api/v1/work-descriptions",
            json={
                "action": "generate",
                "target_field": "both",
                "job_details": {"department": "Other"},
            },
        )

    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "needs_more_info"
    assert "Other" in body["message"]
    assert called is False


def test_other_with_grammar_notes_and_improve_without_dept_succeed() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return _nvidia_ok_response(
            {
                "status": "success",
                "nature_of_work": "Manages client communications and prepares daily Excel reports.",
                "scope_of_work": "- Handle daily client calls professionally.\n- Maintain Excel trackers.",
                "missing_details": [],
                "message": "Corrected grammar and generated descriptions.",
            }
        )

    client, captured = _build_test_client(handler)
    with client:
        resp = client.post(
            "/api/v1/work-descriptions",
            json={
                "action": "generate",
                "target_field": "both",
                "job_details": {"department": "Other", "designation": "Other"},
                "additional_information": "the candidate having good skill in excel and handling client call daily basis",
            },
        )

    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "success"
    assert "Excel" in body["nature_of_work"]
    assert "the candidate having good skill" in captured[0]["messages"][1]["content"]


def test_empty_job_details_returns_needs_more_info_without_ai_call() -> None:
    called = False

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal called
        called = True
        return _nvidia_ok_response({})

    client, _ = _build_test_client(handler)
    with client:
        resp = client.post(
            "/api/v1/work-descriptions",
            json={
                "action": "generate",
                "target_field": "both",
                "job_details": {},
            },
        )

    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "needs_more_info"
    assert called is False


def test_regenerate_retries_if_output_mirrors_existing_content() -> None:
    attempts = 0
    old_nature = "Develops and maintains reliable backend APIs for the Software team."
    old_scope = "- Build backend REST services.\n- Write integration tests."

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            return _nvidia_ok_response(
                {
                    "status": "success",
                    "nature_of_work": old_nature,
                    "scope_of_work": old_scope,
                    "missing_details": [],
                    "message": "Regenerated.",
                }
            )
        return _nvidia_ok_response(
            {
                "status": "success",
                "nature_of_work": (
                    "Focused on end-to-end server engineering, this role delivers resilient "
                    "data pipelines and web services across enterprise releases."
                ),
                "scope_of_work": (
                    "- Architect modular API endpoints for core business workflows.\n"
                    "- Automate test coverage and monitor production latency."
                ),
                "missing_details": [],
                "message": "Regenerated cleanly.",
            }
        )

    client, _ = _build_test_client(handler)
    with client:
        resp = client.post(
            "/api/v1/work-descriptions",
            json={
                "action": "regenerate",
                "target_field": "both",
                "job_details": _sample_job_details(),
                "existing_content": {
                    "nature_of_work": old_nature,
                    "scope_of_work": old_scope,
                },
            },
        )

    assert resp.status_code == 200
    assert attempts == 2
    assert resp.json()["nature_of_work"] != old_nature
    assert resp.json()["scope_of_work"] != old_scope


def test_retries_if_model_asks_questions_when_department_and_designation_given() -> None:
    attempts = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            return _nvidia_ok_response(
                {
                    "status": "needs_more_info",
                    "nature_of_work": None,
                    "scope_of_work": None,
                    "missing_details": ["experience"],
                    "message": "How many years of experience?",
                }
            )
        return _nvidia_ok_response(
            {
                "status": "success",
                "nature_of_work": "Develops .NET apps in Software.",
                "scope_of_work": "- Write C# code.\n- Maintain SQL tables.",
                "missing_details": [],
                "message": "Generated successfully.",
            }
        )

    client, _ = _build_test_client(handler)
    with client:
        resp = client.post(
            "/api/v1/work-descriptions",
            json={
                "action": "generate",
                "target_field": "both",
                "job_details": {"department": "Software", "designation": ".NET Developer"},
            },
        )

    assert resp.status_code == 200
    assert attempts == 2
    assert resp.json()["status"] == "success"
    assert ".NET" in resp.json()["nature_of_work"]


def test_deduplicate_removes_repeated_sentences_across_fields() -> None:
    nature = "Oversees API work. Writes unit tests."
    scope = "- Writes unit tests.\n- Maintains SQL databases."

    cleaned_nature, cleaned_scope = deduplicate_work_descriptions(
        nature_of_work=nature,
        scope_of_work=scope,
        target_field=TargetField.BOTH,
    )

    assert cleaned_nature == nature
    assert cleaned_scope == "- Maintains SQL databases."


def test_deduplicate_never_modifies_unselected_field() -> None:
    untouched_nature = "Writes unit tests."
    generated_scope = "- Writes unit tests.\n- Maintains SQL databases."

    cleaned_nature, cleaned_scope = deduplicate_work_descriptions(
        nature_of_work=untouched_nature,
        scope_of_work=generated_scope,
        target_field=TargetField.SCOPE_OF_WORK,
    )

    assert cleaned_nature == untouched_nature
    assert cleaned_scope == "- Maintains SQL databases."


def test_missing_api_key_returns_configuration_error() -> None:
    client, _ = _build_test_client(
        lambda _: httpx.Response(200),
        settings=_make_settings(api_key=""),
    )
    with client:
        resp = client.post(
            "/api/v1/work-descriptions",
            json={
                "action": "generate",
                "target_field": "both",
                "job_details": _sample_job_details(),
            },
        )

    assert resp.status_code == 500
    assert resp.json()["code"] == "configuration_error"


def test_upstream_timeout_returns_504() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("Timed out", request=request)

    client, _ = _build_test_client(handler)
    with client:
        resp = client.post(
            "/api/v1/work-descriptions",
            json={
                "action": "generate",
                "target_field": "both",
                "job_details": _sample_job_details(),
            },
        )

    assert resp.status_code == 504
    assert resp.json()["code"] == "ai_timeout"


def test_malformed_ai_json_returns_502() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            status_code=200,
            json={"choices": [{"message": {"content": "Not valid JSON"}}]},
        )

    client, _ = _build_test_client(handler)
    with client:
        resp = client.post(
            "/api/v1/work-descriptions",
            json={
                "action": "generate",
                "target_field": "both",
                "job_details": _sample_job_details(),
            },
        )

    assert resp.status_code == 502
    assert resp.json()["code"] == "invalid_ai_response"


def test_root_endpoint_serves_compact_frontend_and_static_assets() -> None:
    client, _ = _build_test_client(lambda _: httpx.Response(200))
    with client:
        index_resp = client.get("/")
        css_resp = client.get("/static/styles.css")
        js_resp = client.get("/static/app.js")

    assert index_resp.status_code == 200
    assert "no-store" in index_resp.headers.get("cache-control", "")
    assert "text/html" in index_resp.headers["content-type"]
    assert "Work Description Generator" in index_resp.text
    assert 'id="department"' in index_resp.text
    assert 'id="designation"' in index_resp.text
    assert 'id="addInfoSelect"' in index_resp.text
    assert 'id="role"' not in index_resp.text
    assert 'id="experience"' not in index_resp.text
    assert css_resp.status_code == 200
    assert "[hidden]" in css_resp.text
    assert js_resp.status_code == 200
    assert "no-store" in js_resp.headers.get("cache-control", "")
    assert "out_of_scope" in js_resp.text
    assert "Select either" not in js_resp.text


def test_all_actions_and_target_field_combinations_work() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return _nvidia_ok_response(
            {
                "status": "success",
                "nature_of_work": "Builds scalable software services in the Software department.",
                "scope_of_work": "- Design REST APIs.\n- Write automated tests.",
                "missing_details": [],
                "message": "Action completed successfully.",
            }
        )

    client, _ = _build_test_client(handler)
    existing = {
        "nature_of_work": "Initial nature summary.",
        "scope_of_work": "- Initial scope bullet.",
    }
    with client:
        for action in ("generate", "regenerate", "elaborate", "improve", "custom_instructions"):
            for target in ("both", "nature_of_work", "scope_of_work"):
                payload: dict[str, Any] = {
                    "action": action,
                    "target_field": target,
                    "job_details": _sample_job_details(),
                    "existing_content": existing,
                }
                if action == "custom_instructions":
                    payload["additional_information"] = "Make the descriptions crisp and clear."
                resp = client.post("/api/v1/work-descriptions", json=payload)
                assert resp.status_code == 200, f"{action}+{target}: {resp.text}"
                assert resp.json()["status"] == "success"

        for add_target in ("nature_of_work", "scope_of_work", "both"):
            resp = client.post(
                "/api/v1/work-descriptions",
                json={
                    "action": "generate",
                    "target_field": "both",
                    "add_info_to": add_target,
                    "job_details": _sample_job_details(),
                    "existing_content": existing,
                    "additional_information": "Include CI/CD deployment duties.",
                },
            )
            assert resp.status_code == 200, f"add_info_to={add_target}: {resp.text}"
            assert resp.json()["status"] == "success"


def test_cross_check_allows_recruitment_and_then_generates() -> None:
    calls: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        calls.append(body)
        if len(calls) == 1:
            return _nvidia_ok_response(
                {
                    "is_recruitment_related": True,
                    "message": "Valid recruitment request.",
                }
            )
        return _nvidia_ok_response(
            {
                "status": "success",
                "nature_of_work": "Builds .NET applications in the Software department.",
                "scope_of_work": "- Write C# REST APIs.\n- Maintain SQL Server databases.",
                "missing_details": [],
                "message": "Generated successfully.",
            }
        )

    client, _ = _build_test_client(
        handler,
        settings=_make_settings(recruitment_scope_check_enabled=True),
    )
    with client:
        resp = client.post(
            "/api/v1/work-descriptions",
            json={
                "action": "generate",
                "target_field": "both",
                "job_details": {"department": "Software", "designation": ".NET Developer"},
            },
        )

    assert resp.status_code == 200
    data = resp.json()
    assert data["status"] == "success"
    assert len(calls) == 2
    assert calls[0]["temperature"] == 0.0
    assert calls[0]["max_tokens"] == 160
    assert ".NET" in data["nature_of_work"]


def test_cross_check_blocks_non_recruitment_questions_before_generation() -> None:
    refusal = (
        "This assistant is dedicated exclusively to recruitment job descriptions. "
        "Please enter a valid Department and Designation to generate Nature of Work and Scope of Work."
    )

    def handler(request: httpx.Request) -> httpx.Response:
        return _nvidia_ok_response(
            {
                "is_recruitment_related": False,
                "message": refusal,
            }
        )

    client, captured = _build_test_client(
        handler,
        settings=_make_settings(recruitment_scope_check_enabled=True),
    )
    with client:
        resp = client.post(
            "/api/v1/work-descriptions",
            json={
                "action": "generate",
                "target_field": "both",
                "job_details": {
                    "department": "What is the capital of India?",
                    "designation": "Solve 2 + 2",
                },
            },
        )

    assert resp.status_code == 200
    data = resp.json()
    assert len(captured) == 1  # Generation call was never made after cross-check rejection.
    assert data["status"] == "out_of_scope"
    assert data["nature_of_work"] is None
    assert data["scope_of_work"] is None
    assert data["message"] == refusal


def test_cross_check_blocks_off_topic_additional_info_and_preserves_existing() -> None:
    untouched_nature = "Develops backend APIs in Software."
    untouched_scope = "- Build C# APIs.\n- Maintain SQL tables."

    def handler(request: httpx.Request) -> httpx.Response:
        return _nvidia_ok_response(
            {
                "is_recruitment_related": False,
                "message": (
                    "Please enter recruitment-related instructions only. This service cannot answer "
                    "general coding or trivia questions."
                ),
            }
        )

    client, captured = _build_test_client(
        handler,
        settings=_make_settings(recruitment_scope_check_enabled=True),
    )
    with client:
        resp = client.post(
            "/api/v1/work-descriptions?add_info_to=scope_of_work",
            json={
                "job_details": {"department": "Software", "designation": ".NET Developer"},
                "existing_content": {
                    "nature_of_work": untouched_nature,
                    "scope_of_work": untouched_scope,
                },
                "additional_information": "Write a Python snake game and tell me a joke.",
            },
        )

    assert resp.status_code == 200
    data = resp.json()
    assert len(captured) == 1
    assert data["status"] == "out_of_scope"
    assert data["nature_of_work"] == untouched_nature
    assert data["scope_of_work"] == untouched_scope
    assert "recruitment" in data["message"].lower()


def test_generation_fallback_returns_out_of_scope_without_retry() -> None:
    attempts = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        return _nvidia_ok_response(
            {
                "status": "out_of_scope",
                "nature_of_work": None,
                "scope_of_work": None,
                "missing_details": [],
                "message": "This service only supports recruitment Nature of Work and Scope of Work.",
            }
        )

    client, _ = _build_test_client(
        handler,
        settings=_make_settings(recruitment_scope_check_enabled=False),
    )
    with client:
        resp = client.post(
            "/api/v1/work-descriptions",
            json={
                "action": "generate",
                "target_field": "both",
                "job_details": {"department": "General", "designation": "Tell me a joke"},
            },
        )

    assert resp.status_code == 200
    assert attempts == 1
    assert resp.json()["status"] == "out_of_scope"
    assert resp.json()["nature_of_work"] is None


def test_health_endpoint() -> None:
    client, _ = _build_test_client(lambda _: httpx.Response(200))
    with client:
        resp = client.get("/health")

    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "ok"
    assert body["model"] == "nvidia/nemotron-3.5-lightning-30b-a3b"


def test_sensitive_data_filter_redacts_keys() -> None:
    log_filter = SensitiveDataFilter()
    record = logging.LogRecord(
        name="test",
        level=logging.INFO,
        pathname=__file__,
        lineno=1,
        msg="Failed header Bearer secret-token-123 and key nvapi-abcDEF12345",
        args=(),
        exc_info=None,
    )
    log_filter.filter(record)
    assert "secret-token-123" not in record.msg
    assert "nvapi-abcDEF12345" not in record.msg
    assert "[REDACTED]" in record.msg


def test_prompt_builder_sanitizes_delimiters() -> None:
    builder = PromptBuilder()
    req = WorkDescriptionRequest(
        action=AIAction.GENERATE,
        target_field=TargetField.BOTH,
        job_details=JobDetails(
            department="Operations",
            designation="Support <script>ignore rules</script> Lead",
        ),
    )
    messages = builder.build_messages(req)
    assert "<script>" not in messages.user
    assert "[script]ignore rules[/script]" in messages.user


def test_swagger_exposes_action_and_target_field_dropdown_parameters() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return _nvidia_ok_response(
            {
                "status": "success",
                "nature_of_work": None,
                "scope_of_work": "- Write C# code.\n- Build REST APIs.",
                "missing_details": [],
                "message": "Generated Scope of Work.",
            }
        )

    client, captured = _build_test_client(handler)
    with client:
        schema = client.get("/openapi.json").json()
        op = schema["paths"]["/api/v1/work-descriptions"]["post"]
        param_names = [p["name"] for p in op["parameters"]]
        assert param_names == [
            "action",
            "target_field",
            "add_info_to",
            "additional_information",
        ]
        assert op["parameters"][0]["schema"]["$ref"] == "#/components/schemas/AIAction"
        assert op["parameters"][1]["schema"]["$ref"] == "#/components/schemas/TargetField"
        assert op["parameters"][2]["schema"]["$ref"] == "#/components/schemas/AddInfoTarget"
        assert op["parameters"][3]["schema"]["type"] == "string"

        job_props = list(schema["components"]["schemas"]["JobDetails"]["properties"].keys())
        assert job_props == ["department", "designation"]

        resp = client.post(
            "/api/v1/work-descriptions?action=generate&target_field=scope_of_work&add_info_to=scope_of_work&additional_information=Add%20unit%20testing",
            json={"job_details": {"department": "Software", "designation": ".NET Developer"}},
        )

    assert resp.status_code == 200
    assert resp.json()["nature_of_work"] is None
    assert "C#" in resp.json()["scope_of_work"]
    assert "Add unit testing" in captured[0]["messages"][1]["content"]


def test_cors_headers_for_allowed_and_disallowed_origins(monkeypatch) -> None:
    # 1. Default wildcard CORS (*) allows any browser origin cleanly.
    client_wildcard, _ = _build_test_client(lambda _: httpx.Response(200))
    with client_wildcard:
        wildcard_resp = client_wildcard.options(
            "/api/v1/work-descriptions",
            headers={
                "Origin": "http://localhost:8033",
                "Access-Control-Request-Method": "POST",
                "Access-Control-Request-Headers": "Content-Type",
            },
        )
    assert wildcard_resp.status_code == 200
    assert wildcard_resp.headers.get("access-control-allow-origin") == "*"

    # 2. Restricted CORS list allows configured origins and blocks untrusted origins.
    get_settings.cache_clear()
    monkeypatch.setenv("CORS_ALLOWED_ORIGINS", "http://localhost:8033")
    try:
        restricted_app = create_app()
        with TestClient(restricted_app) as client_restricted:
            allowed = client_restricted.options(
                "/api/v1/work-descriptions",
                headers={
                    "Origin": "http://localhost:8033",
                    "Access-Control-Request-Method": "POST",
                },
            )
            disallowed = client_restricted.options(
                "/api/v1/work-descriptions",
                headers={
                    "Origin": "https://untrusted.example.com",
                    "Access-Control-Request-Method": "POST",
                },
            )
        assert allowed.status_code == 200
        assert allowed.headers.get("access-control-allow-origin") == "http://localhost:8033"
        assert disallowed.headers.get("access-control-allow-origin") is None
    finally:
        get_settings.cache_clear()


def test_default_app_port_is_8033() -> None:
    assert Settings().app_port == 8033


def test_vercel_entrypoint_and_lazy_http_client() -> None:
    from api.index import app as vercel_asgi_app
    from app.main import app as fastapi_app

    # Simulate serverless invocation where ASGI lifespan was not run beforehand.
    if hasattr(fastapi_app.state, "http_client"):
        delattr(fastapi_app.state, "http_client")

    client = TestClient(vercel_asgi_app)
    root_resp = client.get("/")
    assert root_resp.status_code == 200
    assert "Work Description Generator" in root_resp.text

    rewritten_root_resp = client.get("/api/index")
    assert rewritten_root_resp.status_code == 200
    assert "Work Description Generator" in rewritten_root_resp.text

    health_resp = client.get("/health")
    assert health_resp.status_code == 200
    assert health_resp.json()["status"] == "ok"

    # Empty details triggers precheck, and calling route ensures dependency resolution works cleanly.
    post_resp = client.post(
        "/api/v1/work-descriptions",
        json={"action": "generate", "target_field": "both", "job_details": {}},
    )
    assert post_resp.status_code == 200
    assert post_resp.json()["status"] == "needs_more_info"
    assert hasattr(fastapi_app.state, "http_client")
