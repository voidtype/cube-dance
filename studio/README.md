# Cube Dance Studio

This Worker serves the remote MCP endpoint at `/mcp`, the browser session API and the event library at `/library/`. The library runs on the Worker's own origin. It displays submitted code as text and never imports or executes it. Review every file before running it anywhere.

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

- Pairing creates a shared draft. The eight-character code is single-use and expires in ten minutes. Each side has its own credential. The browser stores its key and last synced draft in tab-scoped session storage. Closing Studio pauses sync. Disconnect deletes the shared session. A paired session expires after two hours. A scheduled task deletes expired rows every two minutes.
- The foreground editor polls every 2.5 seconds while linked. An edit checks the last revision atomically. Local changes stay in the editor on conflict until the artist chooses which version to keep. Agent replacements auto-preview in a sandboxed iframe with a disposable worker, a network-denying content policy and a frame timeout. The renderer receives bounded pixel arrays. Manual unpaired Run and Save remain trusted operations.
- Manual submission uses a separate ten-minute staging row without a pairing code or goal. Submitted versions are immutable snapshots, unique per session and revision. They persist after disconnection or expiry. No Python runs on the Worker.
- Submission is open. Names are credits, not verified identities. Rate limits apply. The event passphrase unlocks the library. It stays in page memory until lock or navigation. Never include it in the pairing prompt.


## GitHub App review

Run `node register.mjs` and open the loopback registration page on the organiser’s Mac. Approve the private GitHub App as voidtype. Select **Only select repositories** and grant access to **cube-dance** alone. No webhook or workflow access is needed. The callback uses a single-use state and writes the app credential to a private, owner-only file outside the checkout.

After installation, pipe the JSON file into the Worker secret. Do not print the contents or paste them into chat.

```sh
wrangler secret put GITHUB_APP < "$HOME/Library/Application Support/Cube Dance/Studio/github-app.json"
```

Each submission inserts a review queue row in the same database transaction. A scheduled task checks for one pending review every two minutes. It requests a short-lived installation token restricted to the known repo ID, checks for existing PRs including closed ones and writes a receipt under `submissions/`. The public receipt contains a number and a passphrase-gated link. No Python, song, credit, goal or password is included. Review and merge are manual. A failed attempt leaves the file available in the library and the queue retries after fifteen minutes. With no GitHub App secret, receipts queue without contacting GitHub.
