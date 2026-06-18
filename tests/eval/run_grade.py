import sys
import google.auth
from google.auth.credentials import Credentials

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
        pass

def mock_default(*args, **kwargs):
    return DummyCredentials(), "mock-project-id"

google.auth.default = mock_default

import os
from dotenv import load_dotenv
load_dotenv()

os.environ["GOOGLE_CLOUD_PROJECT"] = "mock-project-id"
os.environ["GOOGLE_CLOUD_LOCATION"] = "global"

from google.agents.cli.main import main

if __name__ == "__main__":
    # Remove any project ID check failures by patching sys.argv
    if "--project" not in sys.argv:
        sys.argv.extend(["--project", "mock-project-id"])
    main()
