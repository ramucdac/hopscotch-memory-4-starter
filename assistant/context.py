"""Context control: what the model sees on each call (Memory 4).

The checkpointer (Memory 3) saves the whole thread and loads it back every turn.
Without a limit, every turn sends more tokens than the one before. This module
holds the tools that put the limit back:

- ``trim_for_model``: send only the newest messages that fit a token budget.
  The saved thread does not change. Older messages are still in the checkpoint;
  the model just does not see them.
"""

from langchain_core.messages import trim_messages
from langchain_core.messages.utils import count_tokens_approximately

from assistant.config import MAX_CONTEXT_TOKENS


# ---------------------------------------------------------------------------
# Trimming
# ---------------------------------------------------------------------------
def trim_for_model(messages: list) -> list:
    """Return the newest messages that fit MAX_CONTEXT_TOKENS, as a valid history.

    start_on="human": the trimmed list never starts with a tool result whose
    tool request was cut off. end_on: it ends where the agent is called, after a
    human message or a tool result.
    """
    trimmed = trim_messages(
        messages,
        strategy="last",
        token_counter=count_tokens_approximately,
        max_tokens=MAX_CONTEXT_TOKENS,
        start_on="human",
        end_on=("human", "tool"),
    )
    if trimmed:
        return trimmed
    # One turn is larger than the whole budget: keep that turn, from its question.
    last_human = max(i for i, m in enumerate(messages) if m.type == "human")
    return messages[last_human:]

