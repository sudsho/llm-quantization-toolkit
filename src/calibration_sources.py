"""Mix calibration data from multiple sources.

Wikitext alone biases toward English encyclopedic prose. For models we will
serve in mixed traffic (chat + code + tools), it helps to mix code and chat
turns into the calibration set. autoawq and auto-gptq both accept the same
shape of input, so the mixer is shared.
"""
from __future__ import annotations

from typing import Any

from .calibration import CalibSample, build_calibration
from .utils import get_logger

log = get_logger(__name__)


def build_mixed_calibration(
    tokenizer: Any,
    n_total: int,
    seq_len: int,
    seed: int = 1729,
    fractions: dict[str, float] | None = None,
) -> list[CalibSample]:
    """Concatenate samples from wikitext + the_stack + openassistant.

    `fractions` maps source name to its share. Defaults to 60/25/15.
    """
    fractions = fractions or {"wikitext": 0.6, "code": 0.25, "chat": 0.15}
    sources = {
        "wikitext": ("wikitext", "wikitext-2-raw-v1", "train"),
        "code": ("bigcode/the-stack-smol", None, "train"),
        "chat": ("OpenAssistant/oasst1", None, "train"),
    }

    out: list[CalibSample] = []
    for name, frac in fractions.items():
        n = max(1, int(round(n_total * frac)))
        ds_name, subset, split = sources[name]
        log.info("calibration source=%s frac=%.2f n=%d", name, frac, n)
        try:
            samples = build_calibration(
                tokenizer=tokenizer,
                n_samples=n,
                seq_len=seq_len,
                dataset_name=ds_name,
                subset=subset or "default",
                split=split,
                seed=seed,
            )
        except Exception as e:  # noqa: BLE001
            log.warning("source %s failed (%s); skipping", name, e)
            continue
        out.extend(samples)
    return out[:n_total]
