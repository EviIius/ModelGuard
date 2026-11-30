import type { PredictResponse, ValidationBundle } from "./types";

export interface LoadedBundle {
  bundle: ValidationBundle;
  source: "live_api" | "static_snapshot";
}

export async function fetchValidationBundle(): Promise<LoadedBundle> {
  try {
    const res = await fetch("/api/validation/summary");
    if (res.ok) {
      const bundle = (await res.json()) as ValidationBundle;
      return { bundle, source: "live_api" };
    }
  } catch {
    // Fall through to static snapshot for portfolio / GitHub Pages hosting
  }

  const staticRes = await fetch("./validation_bundle.json");
  if (!staticRes.ok) {
    throw new Error(
      "Could not load validation bundle from /api/validation/summary or /validation_bundle.json"
    );
  }
  const bundle = (await staticRes.json()) as ValidationBundle;
  return { bundle, source: "static_snapshot" };
}

export async function scoreComplaintNarrative(narrative: string): Promise<PredictResponse> {
  const res = await fetch("/api/predict", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ narrative }),
  });

  if (!res.ok) {
    let detail = `Inference request failed (${res.status})`;
    try {
      const body = (await res.json()) as { detail?: string };
      if (body.detail) {
        detail = typeof body.detail === "string" ? body.detail : JSON.stringify(body.detail);
      }
    } catch {
      // keep default error text
    }
    throw new Error(detail);
  }

  return (await res.json()) as PredictResponse;
}
