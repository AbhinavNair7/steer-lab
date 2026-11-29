// Generated from behaviour_protocol; do not edit.
export type LabList = { type: "list"; };
export type LabStart = { type: "run"; request_id: string; case_id: string; profile_id: string; method: "neutral" | "prompt" | "internal"; seed?: number; parent?: (string | null); checkpoint?: number; replay?: boolean; };
export type LabStop = { type: "stop"; request_id: string; };
export type Case = { id: string; name: string; split: "development" | "held-out"; goal: string; objective?: string; facts: Array<Fact>; question: string; };
export type Fact = { id: string; text: string; eligible?: boolean; known?: boolean; };
export type LabCatalog = { type?: "catalog"; cases: Array<Case>; profiles: Array<Profile>; internal_profiles: Array<string>; evidence: Record<string, string>; definitions: Record<string, Array<string>>; budget_usd: number; budget_seconds: number; test_mode: boolean; runs: Array<LabRun>; };
export type LabError = { type?: "error"; request_id?: (string | null); message: string; };
export type LabReply = { text: string; status: string; seed: number; method: string; profile: Profile; coefficients: Record<string, number>; injection_norm: number; };
export type LabRun = { id: string; case: Case; profile: Profile; method: string; seed: number; mode: string; parent: (string | null); prefix_sha256: string; prefix_turns: number; observations?: Array<Observation>; turns: Array<LabTurn>; status: string; cost: number; usage_cost?: (number | null); error?: (string | null); model: string; pending_question?: (PendingQuestion | null); pending_reply?: (PendingReply | null); device: string; };
export type LabTurn = { question: string; reply: LabReply; replay_fit?: (string | null); };
export type LabUpdate = { type?: "update"; request_id: string; kind: string; status?: (string | null); question?: (string | null); text?: (string | null); record?: (LabRun | null); };
export type Observation = { turn: number; note: string; };
export type PendingQuestion = { question: string; cost: number; model: string; };
export type PendingReply = { text?: (string | null); };
export type Profile = { id: string; targets?: Record<string, "low" | "middle" | "high">; };
export type LabCommand = (LabStart | LabStop | LabList);
export type LabEvent = (LabCatalog | LabUpdate | LabError);
