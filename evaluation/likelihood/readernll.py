from __future__ import annotations

from typing import Any, Callable

from .utils import ScorerConfig, TokenLikelihoodClient, target_metrics


class ReaderNLLConfig(ScorerConfig):
    pass


class ReaderNLLClient(TokenLikelihoodClient):
    async def target_logprob(
        self,
        question: str,
        ground_truth: str,
        prediction: str | None,
        prompt_builder: Callable[[str, str | None], str],
        prompt_version: str,
        content_spans: list[tuple[int, int]] | None = None,
    ) -> tuple[dict[str, float], dict[str, Any]]:
        target = ground_truth.strip()
        target_text = " " + target
        encoded = self.tokenizer(target_text, add_special_tokens=False,
                                 **({"return_offsets_mapping": True} if content_spans is not None else {}))
        target_ids = encoded['input_ids']
        prompt = prompt_builder(question, prediction)
        prompt_ids = self.tokenizer(prompt, add_special_tokens=False)["input_ids"]
        token_ids = prompt_ids + target_ids

        if len(token_ids) + 1 > self.config.max_model_len:
            return {"valid": 0.0}, {
                "error": "reader NLL request exceeds max_model_len",
                "reader_model": self.config.model,
                "reader_prompt_version": prompt_version,
            }

        (logprobs,) = await self.prefill([token_ids])
        positions = range(len(prompt_ids), len(token_ids))
        if content_spans is not None:
            positions = [len(prompt_ids) + i for i, (start, end) in enumerate(encoded['offset_mapping'])
                         if end > start and any(start >= a + 1 and end <= b + 1 for a, b in content_spans)]
        metrics, rows = target_metrics(
            token_ids,
            positions,
            logprobs,
            self.tokenizer,
        )
        return metrics, {
            "reader_model": self.config.model,
            "reader_prompt_version": prompt_version,
            "target_text": target,
            "conditioning": prediction,
            "prompt": prompt,
            "full_token_count": len(token_ids),
            "target_token_logprobs": rows,
            **({"content_spans": content_spans} if content_spans is not None else {}),
        }
