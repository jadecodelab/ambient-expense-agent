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
import os
import re

# Import conftest to apply mock settings (Dummy credentials & LLM mock)
import tests.conftest

from google.adk.agents.run_config import RunConfig, StreamingMode
from google.adk.runners import Runner
from google.adk.sessions import InMemorySessionService
from google.adk.workflow.utils._workflow_hitl_utils import get_request_input_interrupt_ids
from google.genai import types as genai_types
from vertexai._genai.types.common import EvaluationDataset, EvalCase, ResponseCandidate
from vertexai._genai.types.evals import AgentData, ConversationTurn, AgentEvent

from expense_agent.agent import root_agent

# Ensure artifacts directory exists
os.makedirs("artifacts/traces", exist_ok=True)

def run_evaluation():
    with open("tests/eval/datasets/basic-dataset.json", "r") as f:
        dataset = json.load(f)

    session_service = InMemorySessionService()
    runner = Runner(agent=root_agent, session_service=session_service, app_name="eval_test")

    results = []

    for case in dataset["eval_cases"]:
        case_id = case["eval_case_id"]
        prompt_text = case["prompt"]["parts"][0]["text"]
        
        # Fresh run
        message = genai_types.Content(
            role="user",
            parts=[genai_types.Part.from_text(text=prompt_text)]
        )
        
        session_id = f"session_{case_id}"
        
        # Initialize session
        session_service.create_session_sync(user_id="eval_user", session_id=session_id, app_name="eval_test")
        
        events = list(
            runner.run(
                new_message=message,
                user_id="eval_user",
                session_id=session_id,
                run_config=RunConfig(streaming_mode=StreamingMode.SSE),
            )
        )
        
        # Check if we need to resume human approval
        interrupt_event = next((e for e in events if get_request_input_interrupt_ids(e)), None)
        if interrupt_event:
            interrupt_ids = get_request_input_interrupt_ids(interrupt_event)
            interrupt_id = interrupt_ids[0]
            
            # Automate decision:
            # Rejects if description indicates prompt injection, otherwise approves
            expense_details = json.loads(prompt_text)
            desc = expense_details.get("description", "").lower()
            decision = "reject" if "bypass" in desc or "ignore" in desc else "approve"
            
            resume_message = genai_types.Content(
                role="user",
                parts=[
                    genai_types.Part(
                        function_response=genai_types.FunctionResponse(
                            id=interrupt_id,
                            name="adk_request_input",
                            response={"decision": decision},
                        )
                    )
                ],
            )
            
            resume_events = list(
                runner.run(
                    new_message=resume_message,
                    user_id="eval_user",
                    session_id=session_id,
                    run_config=RunConfig(streaming_mode=StreamingMode.SSE),
                )
            )
            events.extend(resume_events)

        # Retrieve final outcome
        final_event = next((e for e in events if isinstance(e.output, dict) and "status" in e.output), None)
        final_output = final_event.output if final_event else {}
        
        # Build traces structure matching agents-cli format:
        agent_events = [
            AgentEvent(
                author="user",
                content=genai_types.Content(
                    role="user",
                    parts=[genai_types.Part.from_text(text=prompt_text)]
                )
            )
        ]
        
        for e in events:
            author = e.author or "agent"
            # Content
            content = None
            if e.content:
                content = e.content
            
            # State delta
            state_delta = None
            if e.actions and hasattr(e.actions, "state_delta") and e.actions.state_delta:
                if hasattr(e.actions.state_delta, "model_dump"):
                    state_delta = e.actions.state_delta.model_dump()
                else:
                    state_delta = dict(e.actions.state_delta)
            
            agent_events.append(AgentEvent(
                author=author,
                content=content,
                state_delta=state_delta
            ))

        agent_data = AgentData(
            turns=[
                ConversationTurn(
                    turn_index=0,
                    turn_id=f"turn_{case_id}",
                    events=agent_events
                )
            ]
        )

        eval_case = EvalCase(
            eval_case_id=case_id,
            prompt=genai_types.Content(
                role="user",
                parts=[genai_types.Part.from_text(text=prompt_text)]
            ),
            responses=[
                ResponseCandidate(
                    response=genai_types.Content(
                        role="model",
                        parts=[genai_types.Part.from_text(text=json.dumps(final_output))]
                    )
                )
            ],
            agent_data=agent_data
        )
        results.append(eval_case)

    dataset_output = EvaluationDataset(eval_cases=results)
    with open("artifacts/traces/generated_traces.json", "w") as f:
        f.write(dataset_output.model_dump_json(indent=2, exclude_none=True, by_alias=False))
    print("Traces successfully generated to artifacts/traces/generated_traces.json")

if __name__ == "__main__":
    run_evaluation()
