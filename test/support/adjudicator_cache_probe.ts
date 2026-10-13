// Probe for test/adjudicator_prompt_cache.test.ts. OE_PROMPT_CACHE is read when subagents.ts is
// imported, so each flag setting needs its own process: the test runs this file twice and reads the
// JSON line it prints — the content shape of the master adjudicator's system and case messages.
import { AgentOrchestrator } from "../../src/agents/orchestrator.ts";
import { DataHttpClient } from "../../src/agents/data_client.ts";
import { AgentInvestigationRequestSchema } from "../../src/agents/models.ts";
import { FixtureDataService } from "./fixture_data_service.ts";
import { people1104, resolve1104 } from "./fixtures.ts";
import { ScriptedChatModel } from "./scripted_llm.ts";
import { FakeSubagent } from "./subagents.ts";

const ADJUDICATION = {
  raw_score: 0,
  verdict_band: "monitor",
  case_archetype: "non_rental_absentee_owner",
  reasoning_summary: "Synthetic.",
  why_not_higher: ["Synthetic."],
  why_not_lower: ["Synthetic."],
  records_read: {
    occupancy_signal: "non_owner_occupancy",
    nonowner_occupancy_strength: 6,
    reasoning: "Synthetic.",
    driving_heuristic_ids: ["owner_identity_and_mailing"],
  },
};

class RecordingModel extends ScriptedChatModel {
  seen: unknown[][] = [];
  override async invoke(messages: unknown, config?: unknown, bound?: readonly string[]) {
    this.seen.push(messages as unknown[]);
    return super.invoke(messages, config, bound);
  }
}

function shape(content: unknown): unknown {
  if (typeof content === "string") return "string";
  return (content as Array<Record<string, unknown>>).map((block) => ({
    type: block["type"],
    cache_control: block["cache_control"] ?? null,
  }));
}

const payload = resolve1104() as any;
const server = new FixtureDataService({
  resolve: payload,
  address_people: people1104(),
  address_records: { records_by_source: payload.records_by_source, unsupported_shapes: [] },
  schema: { tables: [], access_paths: [], caveats: [] },
});
try {
  const model = new RecordingModel([[{ name: "submit_case_adjudication", args: ADJUDICATION }]]);
  const orch = new AgentOrchestrator({
    data: new DataHttpClient(server.url),
    subagent: new FakeSubagent(),
    master_llm: model as any,
  });
  const assessment = await orch.investigate(
    AgentInvestigationRequestSchema.parse({ address: "1104 SPRING RUN RD", zip: "40514" }),
  );
  const call = model.seen.at(-1) as Array<{ content: unknown }>;
  console.log(
    JSON.stringify({
      verdict_band: assessment.adjudication.verdict_band,
      system: shape(call[0]?.content),
      case: shape(call[1]?.content),
      instruction: shape(call[2]?.content),
    }),
  );
} finally {
  server.close();
}
