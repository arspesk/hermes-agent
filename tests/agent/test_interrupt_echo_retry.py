from unittest.mock import patch

from tests.agent import test_run_agent as _base
from tests.agent.test_run_agent import _mock_response, agent  # noqa: F401  (fixture)


class TestInterruptEchoRetry:
    """local patch 2026-10-08 interrupt-echo: a reply that is only the redirect
    placeholder is retried, never delivered."""

    def test_placeholder_echo_is_retried(self, agent):
        _base.TestRunConversation._setup_agent(None, agent)
        agent.base_url = "http://127.0.0.1:1234/v1"
        echo = _mock_response(content="[response interrupted]", finish_reason="stop")
        real = _mock_response(content="Here is the real answer.", finish_reason="stop")
        agent.client.chat.completions.create.side_effect = [echo, real]
        with (
            patch.object(agent, "_persist_session"),
            patch.object(agent, "_save_trajectory"),
            patch.object(agent, "_cleanup_task_resources"),
        ):
            result = agent.run_conversation("answer me")
        assert result["final_response"] == "Here is the real answer."
        assert result["api_calls"] == 2
        assert not any(
            m.get("role") == "assistant" and "[response interrupted]" in str(m.get("content"))
            for m in result["messages"]
        )

    def test_real_text_mentioning_placeholder_is_kept(self):
        from agent.conversation_loop import _is_interrupt_echo
        from agent.agent_runtime_helpers_placeholders import _INTERRUPTED_PLACEHOLDER
        assert _is_interrupt_echo("[response interrupted]")
        # upstream #132949 rewording: the current placeholder spelling is an echo too.
        assert _is_interrupt_echo(_INTERRUPTED_PLACEHOLDER)
        assert _is_interrupt_echo("  [This response was interrupted by a user correction.]\n[response interrupted] ")
        assert not _is_interrupt_echo("Your last run showed [response interrupted] because the PC slept.")
        assert not _is_interrupt_echo("")
        assert not _is_interrupt_echo(None)
