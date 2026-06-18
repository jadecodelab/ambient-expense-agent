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

import os
import json
import google.auth
from google.auth.credentials import Credentials
from google.adk.agents.llm_agent import LlmAgent
from google.adk.events.event import Event
from google.genai import types


class DummyCredentials(Credentials):
    def __init__(self):
        super().__init__()
        self.token = "mock-token"
        self._project_id = "mock-project-id"

    def refresh(self, request):
        self.token = "mock-token"

    @property
    def valid(self):
        return True

    @property
    def expired(self):
        return False

    @property
    def quota_project_id(self):
        return "mock-project-id"

    def before_request(self, request, method, url, headers):
        # Keep before_request as a no-op to avoid gRPC 'Illegal header key' errors
        pass


# Mock google.auth.default globally for tests
def mock_default(*args, **kwargs):
    return DummyCredentials(), "mock-project-id"


google.auth.default = mock_default

# Set environment variables for tests
os.environ["GOOGLE_CLOUD_PROJECT"] = "mock-project-id"
os.environ["GOOGLE_CLOUD_LOCATION"] = "global"
os.environ["GOOGLE_GENAI_USE_VERTEXAI"] = "True"


# Mock LlmAgent's async execution to avoid real network calls during tests
async def mock_llm_agent_run_async_impl(self, ctx):
    review = {
        "risk_level": "LOW",
        "risk_factors": ["None"],
        "summary": "Mocked LLM review: no risks found."
    }
    yield Event(
        content=types.Content(
            role="model",
            parts=[types.Part.from_text(text=json.dumps(review))]
        ),
        output=review
    )

LlmAgent._run_async_impl = mock_llm_agent_run_async_impl

