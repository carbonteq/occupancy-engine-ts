import { describe, expect, test } from "bun:test";
import { hasCorroboratedRisk, scoreResults } from "../src/agents/scoring.ts";
import type { HeuristicAgentResult } from "../src/agents/models.ts";

// X-094: the verdict band must not depend on `confidence`. Every catalog heuristic declares
// `confidence: "medium"` and the worker prompt says so too, so a "high" value only ever appeared
// when a model ignored its instructions. Haiku 4.5 did; Haiku 5.5 does not, which made
// `high_priority_review` unreachable. These tests pin the evidence-derived gate instead.

function result(over: Partial<HeuristicAgentResult> = {}): HeuristicAgentResult {
  return {
    heuristic_id: "subject_occupancy_surfaces",
    status: "triggered",
    direction: "risk",
    score: 3,
    confidence: "medium",
    finding: "synthetic",
    interpretation: {} as HeuristicAgentResult["interpretation"],
    evidence_for: [],
    evidence_against: [],
    missing_evidence: [],
    evidence_refs: [],
    data_queries: [],
    tool_errors: [],
    validation_errors: [],
    query_repair_attempts: 0,
    raw_model_failures: [],
    caveats: [],
    needs_second_pass: false,
    error: null,
    ...over,
  } as HeuristicAgentResult;
}

// Two corroborating risk heuristics scoring 5 each -> final score 10, over the threshold of 9.
const corroborated = [
  result({ heuristic_id: "subject_occupancy_surfaces", score: 5 }),
  result({ heuristic_id: "owner_identity_and_mailing", score: 5 }),
];

describe("verdict bands", () => {
  test("reaches high_priority_review on corroborated risk, with every confidence at medium", () => {
    const out = scoreResults(corroborated);
    expect(out.final_score).toBe(10);
    expect(out.band).toBe("high_priority_review");
    expect(corroborated.every((r) => r.confidence === "medium")).toBe(true);
  });

  test("a single high-scoring heuristic is not corroboration, so it stays at review", () => {
    const solo = [result({ score: 10 })];
    const out = scoreResults(solo);
    expect(out.final_score).toBe(10);
    expect(hasCorroboratedRisk(solo)).toBe(false);
    expect(out.band).toBe("review");
  });

  test('confidence "high" no longer buys the top band on its own', () => {
    const loud = [result({ score: 10, confidence: "high" })];
    expect(scoreResults(loud).band).toBe("review");
  });

  test("inconclusive results score nothing and cannot corroborate", () => {
    const hedged = [
      result({ heuristic_id: "subject_occupancy_surfaces", status: "inconclusive", score: 0, evidence_for: [] }),
      result({ heuristic_id: "owner_identity_and_mailing", score: 5 }),
    ];
    const out = scoreResults(hedged);
    expect(out.risk_points).toBe(5);
    expect(hasCorroboratedRisk(hedged)).toBe(false);
    expect(out.band).toBe("review");
  });

  test("band thresholds are 9 / 4 / 2", () => {
    const at = (score: number) => scoreResults([result({ score })]).band;
    expect(at(1)).toBe("low_evidence");
    expect(at(2)).toBe("monitor");
    expect(at(3)).toBe("monitor");
    expect(at(4)).toBe("review");
    expect(at(8)).toBe("review");
    // 9 alone is not enough without corroboration
    expect(at(9)).toBe("review");
    expect(scoreResults(corroborated).band).toBe("high_priority_review");
  });

  test("manual_verification fires on the real case-quality id", () => {
    const flagged = [
      result({ heuristic_id: "case_quality_and_synthesis", direction: "quality", score: -1, status: "quality" }),
      ...corroborated,
    ];
    expect(scoreResults(flagged).band).toBe("manual_verification");
  });
});
