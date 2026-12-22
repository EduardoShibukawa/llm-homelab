/**
 * global-setup.ts — starts the localhost mock agentsview before Playwright
 * runs (before webServer), so /api/sessions has a deterministic source.
 * Uses node:http because the Playwright runner executes this under Node.
 */
import { createServer, type Server } from "node:http";
import { mockAgentsviewHandler, MOCK_AGENTSVIEW_PORT } from "./mock-agentsview";

export default async function globalSetup(): Promise<() => Promise<void>> {
  const server: Server = createServer((req, res) => {
    void (async () => {
      const response = mockAgentsviewHandler(
        new Request(`http://127.0.0.1:${MOCK_AGENTSVIEW_PORT}${req.url ?? "/"}`, {
          method: req.method,
        }),
      );
      res.statusCode = response.status;
      res.setHeader("content-type", response.headers.get("content-type") ?? "application/json");
      res.end(await response.text());
    })();
  });
  await new Promise<void>((resolve) => server.listen(MOCK_AGENTSVIEW_PORT, "127.0.0.1", resolve));
  return async () => {
    await new Promise<void>((resolve) => server.close(() => resolve()));
  };
}