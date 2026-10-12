// Aggregate heuristic agent results into a scored verdict breakdown.
import type { HeuristicAgentResult, ScoreBreakdown, VerdictBand } from "./models.ts";

// Verdict band thresholds on the aggregated final score.
//
// Recalibrated under X-094 (Haiku 4.5 -> 5.5). These are a product operating point, not a constant
// of nature: the two models do not score on the same scale. Mean scoreable heuristic score is 3.78
// on 4.5 and 1.81 on 5.5, because 5.5 returns `inconclusive`/`context` where 4.5 returned
// `triggered`, and `inconclusive` is excluded from scoring below. At the previous 10/7/4 the 5.5
// pipeline under-flagged 17 of the 24 X-083 benchmark addresses relative to 4.5; at 9/4/2 it
// under-flags 6 and over-flags 4, against a floor of 2 under / 3 over measured by running 4.5
// twice over the same addresses.
//
// To flag more aggressively, use 2 for review and 1 for monitor (under-flags 4, over-flags 6).
// Re-derive from files/x094-measurement-2026-10-12: re-scoring the saved runs is deterministic and
// needs no model calls.
const BAND_THRESHOLDS = {
  high_priority_review: 9,
  review: 4,
  monitor: 2,
} as const;

// `high_priority_review` additionally requires corroboration: two or more independent risk
// heuristics that actually triggered with a material score.
//
// This replaces a gate on `confidence === "high"`, which was unsound. Every heuristic in the
// catalog declares `confidence: "medium"` and the worker prompt states "Default confidence if
// triggered: medium", so a result could only ever carry "high" when the model ignored its own
// instructions. Haiku 4.5 did so on 60 of 140 results; Haiku 5.5 complies and never emits "high",
// which made the top band unreachable at any threshold — 7 of 24 benchmark addresses silently lost
// `high_priority_review`. Corroboration is derived from the evidence instead, so the band no longer
// depends on a model-emitted label that nothing in the system specifies.
const CORROBORATION_MIN_HEURISTICS = 2;
const CORROBORATION_MIN_SCORE = 3;

export function scoreResults(results: HeuristicAgentResult[]): ScoreBreakdown {
  const scoreable = results.filter((r) => r.status !== "error" && r.status !== "inconclusive");
  const sum = (pred: (r: HeuristicAgentResult) => boolean) =>
    scoreable.filter(pred).reduce((acc, r) => acc + r.score, 0);
  const riskPoints = sum((r) => r.direction === "risk" && r.score > 0);
  const mitigationPoints = sum((r) => r.direction === "mitigation" && r.score < 0);
  const qualityPoints = sum((r) => r.direction === "quality");
  const finalScore = Math.max(0, riskPoints + mitigationPoints + qualityPoints);
  const band = computeBand(finalScore, results);
  return {
    risk_points: riskPoints,
    mitigation_points: mitigationPoints,
    quality_points: qualityPoints,
    final_score: finalScore,
    band,
  };
}

export function hasCorroboratedRisk(results: HeuristicAgentResult[]): boolean {
  const corroborating = results.filter(
    (r) => r.status === "triggered" && r.direction === "risk" && r.score >= CORROBORATION_MIN_SCORE,
  );
  return corroborating.length >= CORROBORATION_MIN_HEURISTICS;
}

function computeBand(score: number, results: HeuristicAgentResult[]): VerdictBand {
  // The catalog id is `case_quality_and_synthesis`; this read `case_quality`, so the branch never
  // fired. Repaired under X-094 — no result in the 72-run benchmark carries a negative score for
  // this heuristic, so the repair changes no measured outcome.
  if (results.some((r) => r.heuristic_id === "case_quality_and_synthesis" && r.score < 0)) {
    return "manual_verification";
  }
  if (score >= BAND_THRESHOLDS.high_priority_review && hasCorroboratedRisk(results)) {
    return "high_priority_review";
  }
  if (score >= BAND_THRESHOLDS.review) {
    return "review";
  }
  if (score >= BAND_THRESHOLDS.monitor) {
    return "monitor";
  }
  return "low_evidence";
}
