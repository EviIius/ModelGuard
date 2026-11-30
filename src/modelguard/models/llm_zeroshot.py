"""Optional OpenAI-compatible / Ollama zero-shot LLM challenger benchmark adapter."""

from __future__ import annotations

import os
import time
from typing import Any

import httpx
import numpy as np
from sklearn.metrics import accuracy_score, f1_score


def run_optional_llm_benchmark(
    texts: list[str],
    y_true: np.ndarray,
    class_names: list[str],
    sample_size: int = 100,
    seed: int = 42,
) -> dict[str, Any]:
    """
    Evaluate an optional zero-shot LLM challenger if MODELGUARD_LLM_API_URL is configured.
    Skipped cleanly (with transparent benchmark metadata) when no endpoint is set.
    """
    api_url = os.getenv("MODELGUARD_LLM_API_URL", "").strip()
    api_key = os.getenv("MODELGUARD_LLM_API_KEY", "").strip()
    model_id = os.getenv("MODELGUARD_LLM_MODEL", "gpt-4o-mini").strip()

    if not api_url:
        return {
            "name": "llm_zeroshot",
            "display_name": f"Zero-Shot LLM ({model_id})",
            "family": "Generative LLM (Optional)",
            "status": "skipped",
            "reason": "Set MODELGUARD_LLM_API_URL (OpenAI-compatible or Ollama) to run live LLM challenger benchmark.",
            "estimated_cost_per_1k_usd": 0.45,
        }

    rng = np.random.default_rng(seed)
    n = min(sample_size, len(texts))
    indices = rng.choice(len(texts), size=n, replace=False)

    label_list = "\n".join(f"- {c}" for c in class_names)
    system_prompt = (
        "You are a consumer financial complaint classifier. "
        "Respond with ONLY one exact product category from the list below:\n" + label_list
    )

    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    preds: list[int] = []
    latencies_ms: list[float] = []
    prompt_tokens = 0
    completion_tokens = 0

    with httpx.Client(headers=headers, timeout=30.0) as client:
        for idx in indices:
            text = texts[int(idx)][:1200]
            t0 = time.perf_counter()
            resp = client.post(
                api_url,
                json={
                    "model": model_id,
                    "temperature": 0.0,
                    "messages": [
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": text},
                    ],
                },
            )
            resp.raise_for_status()
            latencies_ms.append((time.perf_counter() - t0) * 1000.0)
            body = resp.json()
            usage = body.get("usage", {})
            prompt_tokens += int(usage.get("prompt_tokens", 250))
            completion_tokens += int(usage.get("completion_tokens", 5))
            raw_answer = body["choices"][0]["message"]["content"].strip().lower()

            matched = 0
            for c_idx, cname in enumerate(class_names):
                if cname.lower() in raw_answer or raw_answer in cname.lower():
                    matched = c_idx
                    break
            preds.append(matched)

    y_sub = y_true[indices]
    y_pred = np.array(preds, dtype=int)
    est_cost_1k = ((prompt_tokens / n) * 0.15 + (completion_tokens / n) * 0.60) / 1000.0

    return {
        "name": "llm_zeroshot",
        "display_name": f"Zero-Shot LLM ({model_id})",
        "family": "Generative LLM (Optional)",
        "status": "evaluated",
        "sample_size": int(n),
        "macro_f1": round(float(f1_score(y_sub, y_pred, average="macro")), 4),
        "accuracy": round(float(accuracy_score(y_sub, y_pred)), 4),
        "latency_p50_ms": round(float(np.percentile(latencies_ms, 50)), 2),
        "latency_p95_ms": round(float(np.percentile(latencies_ms, 95)), 2),
        "estimated_cost_per_1k_usd": round(float(est_cost_1k), 4),
    }
