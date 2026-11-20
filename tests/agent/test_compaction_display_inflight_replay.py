"""A carrier's merged in-flight replay is not painted as a second copy of the request.

When the compressed window ends on a user turn, the compressor appends the unfinished request to
the summary carrier itself (``\\n\\n<[STILL IN PROGRESS …] header>\\n<request>`` after the end
marker) instead of writing a standalone replay row. Only the standalone row gets the
``compaction_inflight_task_restatement`` stamp, so the display projection, which keeps whatever
follows the end marker as the carrier's "live ask", painted the restatement as a user bubble. The
request it restates is still stored as its own row and painted from the ancestor session, so a
reopened transcript showed the same prompt twice, the second copy led by the header (#155495).
"""

from agent.compaction_display import project_compaction_message_for_display
from agent.context_compressor import (
    _INFLIGHT_TASK_REPLAY_HEADER as HEADER,
    _MERGED_PRIOR_CONTEXT_HEADER as PRIOR,
    _MERGED_SUMMARY_DELIMITER as DELIMITER,
    _SUMMARY_END_MARKER as END,
    COMPRESSED_SUMMARY_METADATA_KEY,
    SUMMARY_PREFIX,
)
from hermes_cli.web_routers.sessions import _project_for_display

ASK = "Continue the work on the two epics and lmk if you have any questions"


def _carrier(after_marker, *, role="user"):
    """The stored carrier shape: summary, end marker, then whatever the compressor merged after it."""
    head = f"{SUMMARY_PREFIX}\n## Goal\nship the epics\n{END}"
    if isinstance(after_marker, list):
        content = [{"type": "text", "text": head + "\n\n" + after_marker[0]}, *after_marker[1:]]
    else:
        content = head + "\n\n" + after_marker
    return {"role": role, "id": 7, "content": content, "timestamp": 2.0, COMPRESSED_SUMMARY_METADATA_KEY: True}


def test_a_carrier_holding_only_the_restated_request_shows_nothing():
    assert project_compaction_message_for_display(_carrier(f"{HEADER}\n{ASK}")) is None


def test_the_rest_projection_types_that_carrier_hidden_and_keeps_the_original():
    rows = [
        {"role": "user", "id": 1, "content": ASK, "timestamp": 1.0},
        _carrier(f"{HEADER}\n{ASK}"),
        {"role": "assistant", "id": 8, "content": "on it", "timestamp": 3.0},
    ]

    projected = _project_for_display(rows)

    # Rows stay (pagination offsets are row counts); the carrier is collapsed, not deleted.
    assert len(projected) == len(rows)
    assert projected[0].get("display_kind") is None
    assert projected[1]["display_kind"] == "hidden"
    assert "display_content" not in projected[1]
    assert projected[1]["content"] == rows[1]["content"]


def test_prior_tail_content_before_the_restatement_still_shows():
    projected = project_compaction_message_for_display(_carrier(f"the reply that was mid-flight\n\n{HEADER}\n{ASK}"))

    assert projected is not None
    assert projected["content"] == "the reply that was mid-flight"


def test_a_carrier_merged_into_the_tail_keeps_its_prior_context():
    """Delimiter layout: prior-tail content first, then the summary, the end marker and the replay."""
    message = _carrier(f"{HEADER}\n{ASK}")
    message["content"] = f"{PRIOR}\nthe reply that was mid-flight\n{DELIMITER}\n" + message["content"]

    projected = project_compaction_message_for_display(message)

    assert projected is not None
    assert projected["content"] == "the reply that was mid-flight"


def test_a_multipart_carrier_drops_the_restatement_and_its_trailing_parts():
    image = {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}}

    assert project_compaction_message_for_display(_carrier([f"{HEADER}\n{ASK}", image])) is None


def test_a_live_ask_without_the_header_is_still_the_users_turn():
    """A carrier that absorbed a real, not-yet-stored ask keeps painting it (no restatement involved)."""
    projected = project_compaction_message_for_display(_carrier(ASK))

    assert projected is not None
    assert projected["content"] == ASK


def test_a_header_quoted_inside_the_summary_is_not_a_restatement():
    """Detection anchors on the end marker: a header the summary merely quotes changes nothing."""
    message = _carrier(ASK)
    message["content"] = message["content"].replace("ship the epics", f"ship the epics; earlier note: {HEADER}")

    projected = project_compaction_message_for_display(message)

    assert projected is not None
    assert projected["content"] == ASK
