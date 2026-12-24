# Cube Dance Studio

This Worker serves the live draft endpoint at `/live`, the optional remote MCP endpoint at `/mcp`, the browser session API and the event library at `/library/`. The library runs on the Worker's own origin. It displays submitted code as text and never imports or executes it. Review every file before running it anywhere.

## Local development

Use Node 22 or later and Wrangler 4. From this directory run the following commands.

```sh
npm ci
wrangler d1 execute cube-dance-studio --local --file=schema.sql -y
wrangler dev --local --port 8797 --var EVENT_PASSPHRASE:local-test-library-key-only-123
```

In a second terminal run `npm test` here. This uses the actual MCP client over Streamable HTTP and writes synthetic submissions **only to localhost**. The test key above is public and only for local test data. Never use it for a deployment.

For a separate browser instance, run Wrangler on port 8794 with `--env-file` pointing at a private file containing `EVENT_PASSPHRASE`. Keep the file and local database outside the checkout. Pass `--persist-to` with the same private directory for both schema application and the dev server.

From the repository root build and serve the client.

```sh
python3 web/build_pages.py --out /tmp/cube-pages
python3 -m http.server 8162 --directory /tmp/cube-pages --bind 127.0.0.1
```

- [Studio](http://127.0.0.1:8162/studio/) connects to the local Worker automatically on loopback.
- [Library](http://127.0.0.1:8794/library/) uses the event passphrase from your private environment file.
- MCP server URL for a local client is `http://127.0.0.1:8794/mcp`. Hosted assistants cannot reach this address.

## Deployment

Provision a dedicated D1 database, set its ID in wrangler.jsonc and apply schema.sql with `wrangler d1 execute cube-dance-studio --remote --file=schema.sql`. Set the existing event passphrase via `wrangler secret put EVENT_PASSPHRASE` and deploy with `wrangler deploy`. Keep secrets outside the repository and the local preview document root. Check the Worker URL against web/studio-api.js before publishing Pages. The raffle and Studio databases are independent.

## Data and lifecycle

- **Copy for AI** creates an invitation with POST `/invite`. The browser sends its draft and a fresh random UUID agent key. The response includes a separate owner credential and opaque room ID. The browser retains its session and last synced draft in local storage. Only the agent key goes into the prompt. The optional eight-character MCP pairing code is single-use and retired on first agent contact.
- Use `Content-Type: application/json` and identify the client with `User-Agent: CubeDanceStudio/1.0`. The default Python urllib client name can produce a 403 before the request reaches the Worker. The assistant sends JSON to `/live` with `key` and `action` in the body. New clients request `check:true` on invitation. Start with `connect` and `wait:true` to get the confirmed draft in one call. If still pending, save the returned packet ID. The active browser reads it and sends an owner-only acknowledgement to `/ack`. If needed, retry `read` until it returns that packet, `connected:true` and the draft. Stop if the browser fails to respond. This check leaves the revision, code and preview intact. Use `update` with the current integer revision, complete code and optional name and trigger, and `status` for feedback without the source. A 409 means re-read and reconcile. Both `/submit` and the `submit` action require `publicSource:true`. Send it only once the artist approves publishing this exact Python revision on GitHub and confirms their credit. The same applies to `submit_visual`. A 410 means reconnect.
- A per-room Durable Object sends a content-free wakeup over `/watch/<room>` on changes. The browser authenticates separately to fetch the revision, reconciles on reconnect and periodically, and uses short polling if the socket is down. Local conflicts stay visible until the artist chooses. An unused sandbox starts warming when the invitation is created. Every new program gets a fresh opaque iframe with a disposable worker, network-denying content policy and frame timeout. The renderer receives bounded pixel arrays.
- Closing the editor keeps the paired draft and its isolated player live while the site remains visible. Hiding the browser tab pauses sync until it returns. Assistant activity and edits extend the seven-day idle window. Background browser reads do not. Disconnect deletes the session and revokes both keys. A scheduled task deletes expired rows every two minutes.
- Manual submission uses a separate ten-minute staging row without a pairing code or goal. Submitted versions are immutable snapshots, unique per session and revision. They persist after disconnection or expiry. No Python runs on the Worker.
- Submission is open. Names are credits, not verified identities. Rate limits apply. The event passphrase unlocks the library. It stays in page memory until lock or navigation. Never include it in the pairing prompt.


## GitHub App review

Run `node register.mjs` and open the loopback registration page on the organiser’s Mac. Approve the private GitHub App as voidtype. Select **Only select repositories** and grant access to **cube-dance** alone. No webhook or workflow access is needed. The callback uses a single-use state and writes the app credential to a private, owner-only file outside the checkout.

After installation, pipe the JSON file into the Worker secret. Do not print the contents or paste them into chat.

```sh
wrangler secret put GITHUB_APP < "$HOME/Library/Application Support/Cube Dance/Studio/github-app.json"
```

Each submission inserts a review queue row in the same database transaction. Each new receipt starts GitHub delivery immediately in the background. The browser checks its own receipt at `/review` and links the confirmed GitHub PR number when available. Session reads and library file details also return `pr`, which is null while pending. A scheduled task checks for missed or failed deliveries every two minutes. Both paths take the same two-minute lease. It requests a short-lived installation token restricted to the known repo ID, checks for existing PRs including closed ones and writes the exact submitted Python to `submissions/<receipt>.py` in a public branch. The file including comments is public before merge. The PR links to the passphrase-gated entry. Studio never adds the song, title, credit or goal to the GitHub file or description. Keep this folder outside program discovery and deployment. Review and merge are manual. A failed attempt leaves the file available in the library and the queue retries after the lease expires. With no GitHub App secret, receipts queue without contacting GitHub.

## Ocean preview timing

With Chrome installed and Playwright available to Node, run `node tests/studio-ocean.cjs` from the repository root against the local Pages and Worker servers above. Pass the deployed Studio URL as its first argument to check production. It pairs a throwaway session, posts `examples/ocean.py`, checks the browser's successful render and solo levels, and disconnects without submitting. The 30-second target and 45-second ceiling start on the first connection request. This scripted regression excludes the time a chat model spends generating code. To measure a real assistant, start the clock when sending the copied prompt in a fresh chat.
