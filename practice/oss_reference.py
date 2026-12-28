"""Answers for the optional source-reading variants. Check your own attempt first."""

from infra_lab.hf_parity import projection
from infra_lab.split_kv import merge

__all__ = ["projection", "can_free", "hit_length", "merge", "interval"]


def can_free(terminal, pending_receives, last_write, completed):
    return terminal and pending_receives == 0 and last_write <= completed


def hit_length(tokens, namespace, entries, block):
    length = 0
    for end in range(block, len(tokens), block):
        if (namespace, tokens[:end]) not in entries:
            break
        length = end
    return length


def interval(output_tokens, first_count, explicit_empty, elapsed_ms):
    if output_tokens < 2:
        return None
    if explicit_empty:
        return elapsed_ms / output_tokens
    first = first_count if first_count is not None and 0 < first_count < output_tokens else 1
    return elapsed_ms / (output_tokens - first)
