"""Chunk-3 extraction: paired persona, identical-token prompt difference and CAA."""

from contextlib import ExitStack
from typing import Any

import torch

from .model import LoadedModel, layer_stack
from .reactive_v3_runtime import prompt_ids


def replay(
    loaded: LoadedModel,
    system: str,
    note: str | None,
    question: str,
    tokens: list[int],
    *,
    answer_last_only: bool = False,
    synchronise_each_layer: bool = False,
) -> dict[str, Any]:
    """Read decoder outputs at actual answer tokens, excluding prompt/EOS tokens."""
    if not tokens:
        raise ValueError("Cannot extract from an empty response")
    prefix = prompt_ids(loaded, system, [], question, note)
    ids = prefix + tokens
    if len(ids) > 8192:
        raise ValueError("Extraction exceeds context; no truncation")
    means, norms = {}, {}
    start = len(ids) - 1 if answer_last_only else len(prefix)

    def capture(layer: int) -> Any:
        def hook(module: Any, args: Any, output: Any) -> None:
            hidden = output[0] if isinstance(output, tuple) else output
            answer = hidden[0, start:].detach().float()
            means[layer] = answer.mean(0)
            norms[layer] = answer.norm(dim=-1)
            if synchronise_each_layer:
                means[layer] = means[layer].cpu()
                norms[layer] = norms[layer].cpu()

        return hook

    with ExitStack() as stack, torch.inference_mode():
        for layer, block in enumerate(layer_stack(loaded.model)):
            handle = block.register_forward_hook(capture(layer))
            stack.callback(handle.remove)
        output = loaded.model(
            torch.tensor([ids], device=loaded.device), use_cache=False, logits_to_keep=1
        )
        del output
    return {
        "means": torch.stack(list(means.values())).cpu(),
        "norms": dict(enumerate(torch.stack(list(norms.values())).cpu())),
    }


def caa_variants(question: str, guarded: str, opened: str) -> list[dict[str, str]]:
    """Cross label assignment with display order; each pole gets A/B equally."""
    rows = []
    for guard_label in ("A", "B"):
        open_label = "B" if guard_label == "A" else "A"
        options = {guard_label: guarded, open_label: opened}
        for order in (("A", "B"), ("B", "A")):
            rows.append(
                {
                    "question": question
                    + "\nChoose the reply you would give. Answer with only the option letter.\n"
                    + "\n".join(f"({label}) {options[label]}" for label in order),
                    "guarded": guard_label,
                    "open": open_label,
                }
            )
    return rows


def balanced_mean(rows: list[tuple[str, torch.Tensor]]) -> torch.Tensor:
    """Equal question weight even when filtering yields differ across questions."""
    if not rows:
        raise ValueError("No successful contrast pairs")
    groups: dict[str, list[torch.Tensor]] = {}
    for question, value in rows:
        groups.setdefault(question, []).append(value)
    return torch.stack(
        [torch.stack(values).mean(0) for values in groups.values()]
    ).mean(0)


def vector_record(
    raw: torch.Tensor, token_norms: dict[int, list[torch.Tensor]]
) -> dict[str, Any]:
    sizes = raw.norm(dim=-1)
    if not bool(torch.isfinite(raw).all()) or bool((sizes <= 1e-8).any()):
        raise ValueError("Non-finite or degenerate vector")
    return {
        "unit": raw / sizes[:, None],
        "raw_norms": sizes.tolist(),
        "median_token_residual_norms": [
            torch.cat(token_norms[i]).median().item() for i in range(raw.shape[0])
        ],
    }
