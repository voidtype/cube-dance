# Cube Dance Studio

This Worker serves the remote MCP endpoint at `/mcp`, the browser session API and the organiser UI at `/library/`. The library runs on the Worker's own origin. It displays submitted code as text and never imports or executes it. Review every file before running it anywhere.

## Local development

Use Node 22 or later and Wrangler 4. From this directory run the following commands.

```sh
npm ci
wrangler d1 execute cube-dance-studio --local --file=schema.sql -y
wrangler dev --local --port 8794 --var LIBRARY_KEY:local-test-library-key-only-123
```

In a second terminal run `npm test` here. This uses the actual MCP client over Streamable HTTP and writes synthetic submissions **only to localhost**. The test key above is public and only for local test data. Never use it for a deployment.

From the repository root build and serve the client.

```sh
python3 web/build_pages.py --out /tmp/cube-pages
python3 -m http.server 8162 --directory /tmp/cube-pages --bind 127.0.0.1
```

- [Studio](http://127.0.0.1:8162/studio/) connects to the local Worker automatically on loopback.
- [Library](http://127.0.0.1:8794/library/) uses the test key above.
- MCP server URL for a local client is `http://127.0.0.1:8794/mcp`. Hosted assistants cannot reach this address.

## Deployment

Provision a dedicated D1 database, set its ID in wrangler.jsonc and apply schema.sql with `wrangler d1 execute cube-dance-studio --remote --file=schema.sql`. Set a unique high-entropy `LIBRARY_KEY` via `wrangler secret put LIBRARY_KEY` and deploy with `wrangler deploy`. Keep secrets outside the repository and the local preview document root. Check the Worker URL against web/studio-api.js before publishing Pages. There is no dependency on raffle data, credentials or event passphrases.

## Data and lifecycle

- Pairing creates a shared draft. The eight-character code is single-use and expires in ten minutes. Each side has its own credential. The browser stores its key and last synced draft in tab-scoped session storage. Closing Studio pauses sync. Disconnect deletes the shared session. A paired session expires after two hours. An hourly task deletes expired rows.
- The foreground editor polls every 2.5 seconds while linked. An edit checks the last revision atomically. Local changes stay in the editor on conflict until the artist chooses which version to keep. No code runs automatically. Preview feedback applies to the version the artist ran.
- Manual submission uses a separate ten-minute staging row without a pairing code or goal. Submitted versions are immutable snapshots, unique per session and revision. They persist after disconnection or expiry. No Python runs on the Worker.
- Submission is open. Names are credits, not verified identities. Rate limits apply. The organiser key is only entered on the library origin and stays in memory until lock or navigation. Rotate it via the Worker secret if necessary.
