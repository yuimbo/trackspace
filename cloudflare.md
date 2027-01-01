# Cloudflare Tunnel workflow

How we share Trackspace with friends without churning URLs or exposing the admin
port.

## Ports

| Port | Role | Bind | Tunnel target? |
|------|------|------|----------------|
| `--port` (default `5111`) | **Admin** — everything enabled | always `127.0.0.1` | **Never** |
| `--user-port` (default `5112`) | **User** — shared: browse public libraries, log in, upload to your own library; admin operations blocked | `--host` (default `127.0.0.1`) | **Always** |

Point every tunnel at `http://127.0.0.1:5112`. Never expose the admin port.

## Core rule: keep the tunnel process alive

A Quick Tunnel's hostname is tied to the `cloudflared` process. **Restarting
`cloudflared` always changes the URL** and breaks links already shared.

Do **not** restart `cloudflared` for:

- frontend changes — rebuild `cd frontend && npm run build`; Flask serves the new
  hashed assets from `frontend/dist/` immediately;
- backend Python changes — restart the backend process only; `cloudflared` keeps
  the same origin port and the URL stays valid;
- lint/test runs, docs edits, or a browser refresh.

Restart `cloudflared` **only** when the process is dead, the origin port changes,
or the user explicitly asks for a new URL. If exposure must be cut immediately
for a security incident, stop the tunnel (or the backend) and expect a new URL
next time.

## Check the existing tunnel first

```sh
pgrep -fl "cloudflared tunnel.*127\.0\.0\.1:5112"
grep -o 'https://[a-z0-9-]*\.trycloudflare\.com' data/cloudflared.log | tail -1
```

If a tunnel for port `5112` is already running, **reuse its URL** — do not start
another one.

## Starting (only if none is running)

```sh
cloudflared tunnel --no-autoupdate --url http://127.0.0.1:5112 \
  > data/cloudflared.log 2>&1 &
echo $! > data/cloudflared.pid
```

Wait ~15–30 s for Cloudflare DNS to propagate **before opening the new hostname**
(avoiding macOS caching a premature NXDOMAIN). Verify without the local resolver:

```sh
H=$(grep -o 'https://[a-z0-9-]*\.trycloudflare\.com' data/cloudflared.log | tail -1)
curl -s --resolve "$(echo "$H" | sed 's#https://##'):443:104.16.231.132" "$H/api/settings/read-only"
# expect {"ok":true,"read_only":true}
```

If the name still does not resolve after propagation:

```sh
sudo dscacheutil -flushcache && sudo killall -HUP mDNSResponder
```

## Restarting the backend (not the tunnel)

```sh
kill "$(cat /path/to/backend.pid)" 2>/dev/null || true
nohup .venv/bin/python -m backend.app --trust-remote-code --allow-download \
  > data/backend.log 2>&1 &
echo $! > data/backend.pid
curl -s http://127.0.0.1:5112/api/settings/read-only
```

The tunnel URL stays the same because `cloudflared` was untouched.

## Stopping

```sh
kill "$(cat data/cloudflared.pid)"
```

Only do this when you intend to get a new URL next time.

## Stable URL (preferred for long-lived sharing)

Quick Tunnels are temporary by design. For a hostname that survives restarts,
use a named Cloudflare Tunnel with your own domain: `cloudflared tunnel login`,
`cloudflared tunnel create trackspace`, route a DNS name, and run
`cloudflared tunnel run trackspace` with ingress to
`http://127.0.0.1:5112`. Restarts then keep the same hostname. Public
libraries are readable anonymously by design; private libraries are visible only
to their owner (logged in) and the loopback admin port.

## Security checks for the user port

- Origin stays loopback (`--host 127.0.0.1` unless LAN access is intended).
- `/api/settings/read-only` returns `read_only: true` through the tunnel.
- Admin-only mutations (`POST /api/tracks/move`, `/api/roots/add`,
  `/api/supervised/compare`, `/api/clusters/rebuild`, ...) return `403`;
  `/api/supervised/export` returns `403`.
- Owner-scoped writes work only for the logged-in owner: `/api/auth/*`,
  `/api/library/upload*`, `POST /api/libraries/<id>/visibility`. Anonymous
  callers get `401`/`403`. A private library returns `404` to everyone else
  (including on `/api/folders`, `/api/tracks` and `/api/audio`).
- `/api/audio/<non-audio>` returns `404`, while allowed audio extensions stream.
- Absolute root paths are omitted from `/api/folders` and
  `/partials/folder-tree`; job SSE/failure rows are scoped to the selected
  library.
- Sessions use signed cookies; set `TRACKSPACE_COOKIE_SECURE=1` when serving
  over HTTPS so the cookie carries the `Secure` flag. Set
  `TRACKSPACE_PASSWORD_PEPPER` and `TRACKSPACE_SECRET_KEY` in `.env` (otherwise
  they are generated into `data/auth_secret.json`, mode 0600).

See `architecture.md` → *Multi-user libraries, accounts and uploads* and
`backend/services/read_only.py` for the user-port guard/limits.
