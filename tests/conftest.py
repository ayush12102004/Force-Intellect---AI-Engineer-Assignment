import pytest

from solution.pipeline import Assistant
from solution.retrieval import Search


@pytest.fixture(scope="session")
def assistant():
    return Assistant(Search())


@pytest.fixture
def ticket():
    return {"ticket_id": "T-85374", "created_at": "2026-09-15T00:00:00Z",
            "client_id": "C-189", "subject": "", "description": "Please help."}
