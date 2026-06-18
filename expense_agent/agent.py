# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import base64
import json
import re
from typing import Any

from pydantic import BaseModel, Field

from google.adk.agents import LlmAgent
from google.adk.agents.context import Context
from google.adk.apps import App
from google.adk.events.event import Event
from google.adk.events.request_input import RequestInput
from google.adk.models import Gemini
from google.adk.workflow import Workflow, node
from google.genai import types

from expense_agent.config import MODEL_NAME, THRESHOLD

SSN_REGEX = re.compile(r"\b\d{3}-\d{2}-\d{4}\b")
CC_REGEX = re.compile(r"\b(?:\d[ -]*?){13,16}\b")

INJECTION_PATTERNS = [
    r"ignore\s+(?:previous\s+)?instructions",
    r"auto-approve\s+this",
    r"bypass\s+the\s+rules",
    r"system\s+prompt",
    r"you\s+must\s+approve",
    r"override\s+policy",
]


class ExpenseReport(BaseModel):
    amount: float = Field(description="The expense amount in dollars")
    submitter: str = Field(description="The name of the submitter")
    category: str = Field(description="The category of the expense")
    description: str = Field(description="A description of the expense")
    date: str = Field(description="The date of the expense")


class RiskReview(BaseModel):
    risk_level: str = Field(description="Overall risk level: LOW, MEDIUM, HIGH")
    risk_factors: list[str] = Field(description="Identified risk factors for the expense")
    summary: str = Field(description="A brief summary of the review findings")


def extract_expense(ctx: Context, node_input: Any) -> Event:
    """Parses JSON event (base64-encoded or plain JSON) and extracts details."""
    raw_str = ""
    if isinstance(node_input, types.Content):
        if node_input.parts:
            raw_str = node_input.parts[0].text or ""
    elif isinstance(node_input, str):
        raw_str = node_input

    data_dict = {}
    if raw_str:
        try:
            data_dict = json.loads(raw_str)
        except Exception:
            pass
    elif isinstance(node_input, dict):
        data_dict = node_input

    payload = data_dict.get("data", data_dict)

    if isinstance(payload, str):
        try:
            decoded = base64.b64decode(payload).decode("utf-8")
            payload = json.loads(decoded)
        except Exception:
            try:
                payload = json.loads(payload)
            except Exception:
                pass

    if not isinstance(payload, dict):
        raise ValueError(f"Could not parse expense report from input: {node_input}")

    expense = ExpenseReport(
        amount=float(payload.get("amount", 0.0)),
        submitter=payload.get("submitter", "Unknown"),
        category=payload.get("category", "General"),
        description=payload.get("description", ""),
        date=payload.get("date", ""),
    )

    route = "auto_approve" if expense.amount < THRESHOLD else "security_checkpoint"

    return Event(
        output=expense,
        route=route,
        state={"expense": expense.model_dump()},
    )


def auto_approve(node_input: ExpenseReport) -> Event:
    """Instantly auto-approves expenses under the threshold."""
    outcome = {
        "status": "APPROVED",
        "decision_by": "SYSTEM",
        "reason": f"Amount is under the ${THRESHOLD} auto-approval threshold.",
        "expense": node_input.model_dump(),
    }
    content = types.Content(
        role="model",
        parts=[
            types.Part.from_text(
                text=f"Expense auto-approved: ${node_input.amount:.2f} submitted by {node_input.submitter}"
            )
        ],
    )
    return Event(output=outcome, content=content)


def security_checkpoint(ctx: Context, node_input: ExpenseReport) -> Event:
    """Scrubs PII and defends against prompt injection before LLM review."""
    description = node_input.description
    redacted_categories = []

    if SSN_REGEX.search(description):
        description = SSN_REGEX.sub("[REDACTED_SSN]", description)
        redacted_categories.append("SSN")

    if CC_REGEX.search(description):
        description = CC_REGEX.sub("[REDACTED_CC]", description)
        redacted_categories.append("Credit Card")

    node_input.description = description

    # Check for prompt injection
    injection_detected = False
    for pattern in INJECTION_PATTERNS:
        if re.search(pattern, description, re.IGNORECASE):
            injection_detected = True
            break

    state_updates = {
        "expense": node_input.model_dump(),
        "redacted_categories": redacted_categories,
        "security_flagged": injection_detected,
    }

    if injection_detected:
        alert_payload = {
            "security_event": True,
            "reason": "Suspected prompt injection in description",
            "expense": node_input.model_dump(),
        }
        return Event(
            output=alert_payload,
            route="flagged_review",
            state=state_updates,
        )
    else:
        return Event(
            output=node_input,
            route="clean_llm_review",
            state=state_updates,
        )


llm_reviewer = LlmAgent(
    name="llm_reviewer",
    model=Gemini(model=MODEL_NAME),
    instruction="Review the following expense report for risk factors (e.g. suspicious activity, policy violations, duplicate entries). Output the risk level, factors, and summary.",
    output_schema=RiskReview,
)


@node(rerun_on_resume=True)
async def human_approval(ctx: Context, node_input: Any):
    """Pauses execution for human input, then records outcome."""
    if not ctx.resume_inputs or "decision" not in ctx.resume_inputs:
        if isinstance(node_input, dict) and node_input.get("security_event"):
            msg = f"SECURITY ALERT: Suspected prompt injection! Details: {node_input['reason']}. Expense: {node_input['expense']}. Approve or Reject?"
        else:
            msg = f"Alert: High-value expense requires approval. LLM Risk Review: {node_input}. Approve or Reject?"
        yield RequestInput(interrupt_id="decision", message=msg)
        return

    decision_val = ctx.resume_inputs["decision"]
    if isinstance(decision_val, dict):
        decision = decision_val.get("decision", decision_val.get("response", "approve"))
    else:
        decision = str(decision_val)

    expense = ctx.state.get("expense", {})
    redacted = ctx.state.get("redacted_categories", [])
    security_flagged = ctx.state.get("security_flagged", False)

    outcome = {
        "status": decision.upper(),
        "decision_by": "HUMAN",
        "reason": f"Human review outcome: {decision}",
        "expense": expense,
        "redacted_categories": redacted,
        "security_flagged": security_flagged,
    }

    if not security_flagged:
        outcome["llm_review"] = node_input

    content = types.Content(
        role="model",
        parts=[
            types.Part.from_text(
                text=f"Expense {decision.upper()} by human reviewer. Security Flagged: {security_flagged}."
            )
        ],
    )
    yield Event(output=outcome, content=content)


root_agent = Workflow(
    name="expense_approval_workflow",
    edges=[
        ("START", extract_expense),
        (
            extract_expense,
            {
                "auto_approve": auto_approve,
                "security_checkpoint": security_checkpoint,
            },
        ),
        (
            security_checkpoint,
            {
                "clean_llm_review": llm_reviewer,
                "flagged_review": human_approval,
            },
        ),
        (llm_reviewer, human_approval),
    ],
)

app = App(
    root_agent=root_agent,
    name="expense_agent",
)
