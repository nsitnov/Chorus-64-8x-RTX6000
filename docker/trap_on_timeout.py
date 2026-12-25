"""Make vLLM-Moet's peer-to-peer all-reduce stop on a peer timeout instead of summing stale data.

In the dsv41-r43 image a GPU that waits too long for a peer leaves the wait loop and reads whatever is in the
slot. This turns the seven `break`s into a trap, so a hung peer ends the server loudly. vLLM-Moet has the same
fix on main since commit 3355472 (issue #34); drop this step once you build on an image that contains it.
Refuses to touch a file that does not have exactly seven such loops.
"""
import re
import sys
from pathlib import Path

LOOP = re.compile(r"(if \(\+\+spins > \(1u << 27\)\) \{ atomicOr\(timeout_flag, 1u << [\w.]+\); )break; \}")


def patch(text: str) -> str:
    text, n = LOOP.subn(r"\1__threadfence_system(); __trap(); }", text)
    if n != 7:
        raise SystemExit(f"expected 7 timeout loops, found {n}: not the dsv41-r43 source, nothing changed")
    return text


if __name__ == "__main__":
    src = Path(sys.argv[1])
    src.write_text(patch(src.read_text()))
    print(f"{src}: 7 timeouts now trap")
