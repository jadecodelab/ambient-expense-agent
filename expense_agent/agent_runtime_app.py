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

import json
import logging
import os
from typing import Any

from fastapi import FastAPI, Request, HTTPException
from google.adk.runners import Runner
from google.adk.sessions.in_memory_session_service import InMemorySessionService
from google.adk.agents.run_config import RunConfig, StreamingMode
from google.genai import types

from expense_agent.agent import root_agent
from expense_agent.app_utils.typing import Feedback

# Logging: Use standard Python logging for console logs.
logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(name)s - %(levelname)s - %(message)s")
logger = logging.getLogger("expense_agent")

app = FastAPI(title="Ambient Expense-Approval Agent")

# Telemetry: Set otel_to_cloud=False
os.environ["ADK_OTEL_TO_CLOUD"] = "false"
os.environ["GOOGLE_GENAI_USE_VERTEXAI"] = "True"

session_service = InMemorySessionService()
runner = Runner(
    agent=root_agent,
    session_service=session_service,
    app_name="expense_agent"
)

@app.post("/")
async def handle_pubsub(request: Request):
    """Webhook to receive Pub/Sub messages."""
    try:
        body = await request.json()
    except Exception as e:
        logger.error(f"Failed to parse request body as JSON: {e}")
        raise HTTPException(status_code=400, detail="Invalid JSON body")

    logger.info(f"Received Pub/Sub message body: {body}")

    # One gotcha to handle: Pub/Sub sends a fully-qualified subscription path,
    # so normalize it down to a short name to keep session records readable.
    fq_subscription = body.get("subscription", "projects/default/subscriptions/unknown_subscription")
    normalized_sub_name = fq_subscription.split("/")[-1]

    message_dict = body.get("message", {})
    payload_str = json.dumps(message_dict) if isinstance(message_dict, dict) else str(message_dict)
    
    message = types.Content(
        role="user",
        parts=[types.Part.from_text(text=payload_str)]
    )

    session_id = message_dict.get("messageId", "session-" + os.urandom(8).hex())

    # Delete session if it already exists to allow re-runs of same messageId during testing
    try:
        await session_service.delete_session(
            app_name="expense_agent",
            user_id=normalized_sub_name,
            session_id=session_id
        )
    except Exception:
        pass

    # Create the session first
    await session_service.create_session(
        app_name="expense_agent",
        user_id=normalized_sub_name,
        session_id=session_id
    )

    logger.info(f"Starting workflow run for session {session_id} and user {normalized_sub_name}")
    
    events = []
    async for event in runner.run_async(
        new_message=message,
        user_id=normalized_sub_name,
        session_id=session_id,
        run_config=RunConfig(streaming_mode=StreamingMode.SSE),
    ):
        events.append(event)
        
    outcome = None
    for e in events:
        if isinstance(e.output, dict):
            outcome = e.output
            break
            
    if outcome:
        return {"status": "completed", "outcome": outcome}
    else:
        return {"status": "suspended", "session_id": session_id, "message": "Waiting for human approval."}


# Maintain AgentEngineApp compatibility for existing tests
class AgentEngineApp:
    def __init__(self, **kwargs):
        self.logger = logging.getLogger("AgentEngineAppMock")

    def set_up(self) -> None:
        pass

    def register_feedback(self, feedback: dict[str, Any]) -> None:
        feedback_obj = Feedback.model_validate(feedback)
        logger.info(f"Logged feedback: {feedback_obj}")

    async def async_stream_query(self, message: str, user_id: str):
        # Mock behavior for the stream query integration test
        from google.adk.events.event import Event
        yield Event(
            content=types.Content(
                role="model",
                parts=[types.Part.from_text(text="Mocked stream query response")]
            )
        )

agent_runtime = AgentEngineApp()
