import asyncio
from datetime import timedelta
import hashlib
import json
import logging
import os
from uuid import UUID

from fastapi import HTTPException
from temporalio.api.enums.v1 import EventType
from temporalio.client import Client, WorkflowExecutionStatus
from temporalio.exceptions import WorkflowAlreadyStartedError
from temporalio.service import RPCError, RPCStatusCode

from .capabilities import read_lesson, list_practice
from .corpus import PilotError
from .lab_contracts import Operation, validate_operation, verify_result
from .lab_support import initialize
from .network_math import calculate_ipv4
from .pack_models import PackIn, PackOut
from .schemas import ErrorOut, StrictModel


MCP_TOOLS = [read_lesson, list_practice, calculate_ipv4]
logger = logging.getLogger(__name__)


def admission(request):
    if not request.allow_draft_preview:
        return "DRAFT_PREVIEW_APPROVAL_REQUIRED"
    if request.max_tasks < 3:
        return "TASK_BUDGET_EXHAUSTED"
    try:
        validate_operation(Operation(name="calculate_ipv4", arguments={"cidr": request.cidr}))
    except PilotError:
        return "INVALID_PACK_ARGUMENTS"
    return None


def workflow_id(request_id):
    return "study-pack-" + str(request_id)


async def connect():
    try:
        return await asyncio.wait_for(Client.connect(
            os.environ.get("TEMPORAL_ADDRESS", "temporal:7233")), timeout=5)
    except (RuntimeError, RPCError, OSError, TimeoutError) as exc:
        logger.error("Temporal connection failed (%s)", type(exc).__name__)
        raise PilotError("TEMPORAL_UNAVAILABLE") from exc


async def describe(client, request_id):
    handle = client.get_workflow_handle(workflow_id(request_id))
    try:
        return handle, await handle.describe(rpc_timeout=timedelta(seconds=5))
    except RPCError as exc:
        if exc.status == RPCStatusCode.NOT_FOUND:
            raise HTTPException(404, "WORKFLOW_NOT_FOUND") from exc
        raise PilotError("TEMPORAL_UNAVAILABLE") from exc


class EventsOut(StrictModel):
    workflow_id: str
    events: list[str]


def register(app, database, compare_handler, feature_tools):
    errors = {404: {"model": ErrorOut}, 409: {"model": ErrorOut}, 503: {"model": ErrorOut}}

    @app.post("/packs", response_model=PackOut, responses=errors)
    async def start(request: PackIn):
        """Start a real Temporal workflow; retries with the same key must have the same payload."""
        reason = admission(request)
        if reason:
            return PackOut(status="denied", reason_code=reason)
        payload = request.model_dump(mode="json")
        payload["corpus_sha256"] = database().snapshot()["metadata"]["corpus_sha256"]
        fingerprint = hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()
        client = feature_tools or await connect()
        identity = workflow_id(request.request_id)
        try:
            from temporalio.common import WorkflowIDReusePolicy
            handle = await client.start_workflow(
                "StudyPack", payload, id=identity, task_queue="ccna-study-packs",
                id_reuse_policy=WorkflowIDReusePolicy.REJECT_DUPLICATE,
                memo={"request_sha256": fingerprint, "request": payload}, rpc_timeout=timedelta(seconds=5))
            return PackOut(status="running", reason_code="WORKFLOW_ACCEPTED", workflow_id=identity,
                           run_id=handle.first_execution_run_id, mode=request.mode)
        except WorkflowAlreadyStartedError:
            _, description = await describe(client, request.request_id)
            memo = await description.memo()
            if memo.get("request_sha256") != fingerprint:
                raise HTTPException(409, "IDEMPOTENCY_PAYLOAD_CONFLICT")
            return PackOut(status="running", reason_code="EXISTING_WORKFLOW", workflow_id=identity,
                           run_id=description.run_id, mode=request.mode, replayed=True)
        except RPCError as exc:
            raise PilotError("TEMPORAL_UNAVAILABLE") from exc

    @app.get("/packs/{request_id}", response_model=PackOut, responses=errors)
    async def result(request_id: UUID):
        """Read actual engine state; successful parts are revalidated against current source/arithmetic."""
        client = feature_tools or await connect()
        handle, description = await describe(client, request_id)
        if description.status == WorkflowExecutionStatus.RUNNING:
            return PackOut(status="running", reason_code="WORKFLOW_RUNNING",
                           workflow_id=handle.id, run_id=description.run_id)
        if description.status != WorkflowExecutionStatus.COMPLETED:
            return PackOut(status="failed", reason_code="TEMPORAL_EXECUTION_" + description.status.name,
                           workflow_id=handle.id, run_id=description.run_id)
        try:
            output = PackOut.model_validate(await asyncio.wait_for(handle.result(), timeout=5))
            memo = await description.memo()
            accepted = memo["request"]
            expected = PackIn.model_validate({k: v for k, v in accepted.items() if k != "corpus_sha256"})
            if database().snapshot()["metadata"]["corpus_sha256"] != accepted["corpus_sha256"]:
                raise PilotError("SOURCE_REVISION_CHANGED")
            if output.activity_attempts != 3 or len(output.parts) != 3:
                raise ValueError("Unexpected activity inventory")
            expected_kinds = ["explanation", "practice", "calculation"]
            if [part.kind for part in output.parts] != expected_kinds:
                raise ValueError("Unexpected part order")
            for part in output.parts:
                if part.status == "completed":
                    if part.result is None:
                        raise ValueError("Missing result")
                    name = {"explanation": "read_lesson", "practice": "list_practice",
                            "calculation": "calculate_ipv4"}[part.kind]
                    args = ({"cidr": expected.cidr} if part.kind == "calculation"
                            else {"document_id": expected.document_id})
                    verify_result(database(), Operation(name=name, arguments=args), part.result)
            failed = sum(part.status == "failed" for part in output.parts)
            if (output.status != ("failed" if failed == 3 else "partial" if failed else "completed")
                    or output.mode != expected.mode):
                raise ValueError("Inconsistent workflow result")
            return output.model_copy(update={"workflow_id": handle.id, "run_id": description.run_id})
        except (ValueError, KeyError, TimeoutError) as exc:
            raise PilotError("WORKFLOW_OUTPUT_INVALID") from exc

    @app.get("/packs/{request_id}/events", response_model=EventsOut, responses=errors)
    async def events(request_id: UUID):
        """Return actual native Temporal event types, never history payloads or service secrets."""
        client = feature_tools or await connect()
        handle, _ = await describe(client, request_id)
        try:
            history = await asyncio.wait_for(handle.fetch_history(), timeout=5)
        except (RPCError, TimeoutError) as exc:
            raise PilotError("TEMPORAL_UNAVAILABLE") from exc
        return {"workflow_id": handle.id,
                "events": [EventType.Name(event.event_type) for event in history.events]}
