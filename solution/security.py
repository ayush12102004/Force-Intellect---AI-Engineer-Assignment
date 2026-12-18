"""Project internal predictions onto a narrow viewer-specific allowlist."""
import re

ROLES = ("client", "support", "functional", "developer")
REPAIR = re.compile(
    r"\b(?:developer[s]?[- ]only|only (?:the )?(?:assigned )?developer|technical fix|"
    r"hotfix|database (?:repair|change|patch|fix)|(?:apply|install|deploy) (?:a |the )?(?:\S+ )?patch)\b"
    r"|\b(?:restart|reboot|stop|kill|rebuild|clear|reload|pause)\b[^.\n]{0,60}"
    r"\b(?:worker|server|service|daemon|session|cache|queue|database|spooler)\b"
    r"|\b(?:update|alter|drop|change|modify|truncate|delete from|insert into)\b[^.\n]{0,45}"
    r"\b(?:table|database|schema|sql)\b"
    r"|\b[a-z]+(?:_[a-z0-9]+)+\b|\bhf-\d",
    re.I,
)


def restricted_guidance(text):
    """Treat explicit private labels and backend repairs as restricted regardless of source role."""
    return bool(REPAIR.search(text))


def view(prediction, role, user=None, assigned_to=None):
    if role not in ROLES:
        raise ValueError("Unsupported role")
    assigned = (role == "developer" and bool(user and user.strip()) and user == assigned_to)
    result = {"ticket_id": prediction["ticket_id"]}
    # Only the pipeline's public fields can cross this boundary. Never return raw
    # prediction/debug data, citation excerpts, source records or the input text.
    public = prediction["solution"]
    if public is not None:
        # Older prediction files may predate the source privacy checks.
        if any(restricted_guidance(value) for value in [public["summary"], *public["steps"]]):
            result["solution"] = {"summary": "Technical review required.", "steps": []}
        else:
            result["solution"] = {"summary": public["summary"], "steps": public["steps"]}
    if prediction["visibility"] == "manual":
        result["status"] = "Referred for manual review."
    if not prediction["clarity"]["is_clear"]:
        result["missing_information"] = prediction["clarity"]["missing_information"]
        result["suggested_rewrite"] = prediction["clarity"]["suggested_rewrite"]
    if prediction["requires_technical_team"]:
        if assigned:
            result["technical_solution"] = prediction["technical_solution"]
        elif role != "client":
            result["status"] = "Technical review required for the " + prediction["classification"]["module"] + " issue."
    return result
