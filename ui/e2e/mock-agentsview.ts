/**
 * mock-agentsview.ts — localhost-only stand-in for agentsview (:8080) so the
 * Sessões e2e test can exercise the real drill-down path without depending on
 * an external service. Started by e2e/global-setup.ts; never touches the network.
 */

export const MOCK_AGENTSVIEW_PORT = 8790;

export const MOCK_SESSIONS = [
  {
    id: "sess-e2e-001",
    agent: "pi",
    display_name: "e2e-session",
    started_at: "2026-01-01T00:00:00.000Z",
    ended_at: "2026-01-01T00:05:00.000Z",
    message_count: 2,
    total_output_tokens: 120,
    outcome: "succeeded",
  },
];

export const MOCK_MESSAGES = {
  messages: [
    { id: 1, session_id: "sess-e2e-001", ordinal: 0, role: "user", content: "ping do e2e" },
    { id: 2, session_id: "sess-e2e-001", ordinal: 1, role: "assistant", content: "pong do e2e" },
  ],
};

export function mockAgentsviewHandler(req: Request): Response {
  const url = new URL(req.url);
  if (url.pathname === "/api/v1/sessions") {
    return Response.json({ sessions: MOCK_SESSIONS, total: MOCK_SESSIONS.length });
  }
  const msgMatch = url.pathname.match(/^\/api\/v1\/sessions\/([^/]+)\/messages$/);
  if (msgMatch) {
    return Response.json(MOCK_MESSAGES);
  }
  return new Response("not found", { status: 404 });
}