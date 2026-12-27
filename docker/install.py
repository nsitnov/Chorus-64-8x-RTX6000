"""Patch r43p scheduler with champion 64-lane 3-tier acceptance-aware adaptive DSpark width."""
import hashlib
from pathlib import Path

EXPECTED_SHA256 = "ac2bd3f58cfb8f7b2e8ccb1c60b4d186a0445c10d11d8236962fb87c3ca1e323"
DEFAULT_SRC = Path("/usr/local/lib/python3.12/dist-packages/vllm/v1/core/sched/scheduler.py")


def _replace_once(text: str, anchor: str, replacement: str) -> str:
    n = text.count(anchor)
    if n != 1:
        raise SystemExit(f"expected anchor once, found {n}: {anchor!r}")
    return text.replace(anchor, replacement, 1)


def patch(text: str) -> str:
    s = _replace_once(
        text,
        "class Scheduler(SchedulerInterface):",
        "from vllm.v1.core.sched import feedback as _feedback\n\nclass Scheduler(SchedulerInterface):",
    )
    for anchor, extra in (
        (
            "        self.dynamic_sd_lookup: list[int] | None = None\n",
            """        self._feedback_enabled = bool(
            speculative_config and speculative_config.method == "dspark"
            and self.num_spec_tokens == _feedback.MAX_K
            and self.scheduler_config.max_num_seqs <= 64
            and [list(t) for t in (speculative_config.num_speculative_tokens_per_batch_size or [])] == _feedback.SCHEDULE
        )
        if self._feedback_enabled:
            logger.info("DSpark acceptance feedback active: %s", _feedback.TAG)
""",
        ),
        (
            """            num_spec_tokens_to_schedule = self.dynamic_sd_lookup[
                len(num_scheduled_tokens)
            ]
""",
            """            if self._feedback_enabled:
                num_spec_tokens_to_schedule = _feedback.width(
                    self.requests, num_scheduled_tokens, num_spec_tokens_to_schedule
                )
""",
        ),
        (
            """                num_rejected = num_draft_tokens - num_accepted
""",
            """                if self._feedback_enabled and not output_is_stale and not (
                    scheduler_output.num_invalid_spec_tokens or {}
                ).get(req_id, 0):
                    _feedback.observe(request, num_draft_tokens, num_accepted)
""",
        ),
    ):
        s = _replace_once(s, anchor, anchor + extra)
    return s


def install(src: Path = DEFAULT_SRC) -> None:
    digest = hashlib.sha256(src.read_bytes()).hexdigest()
    if digest != EXPECTED_SHA256:
        raise SystemExit(f"unexpected scheduler.py sha256 {digest}; expected {EXPECTED_SHA256}")
    s = patch(src.read_text())
    compile(s, str(src), "exec")
    src.write_text(s)
    print("Patched scheduler.py cleanly for deepseq-1214-ultra:v1")


if __name__ == "__main__":
    install()
