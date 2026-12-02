"""Save a Developer Cloud browser session (the localStorage value X-CUBEAI-WEBAPP-OIDC_TOKEN_RESPONSE, passed on stdin)
into ~/.stmai_token, after verifying it against ST, exactly as ST's notebook script does. Nothing of the token is printed."""
from __future__ import annotations

import json, math, os, sys, tempfile, time
from pathlib import Path

import requests

ORIGIN = "https://stedgeai-dc.st.com"


def parse_session(raw: str) -> dict:
    token = json.loads(raw)
    if isinstance(token, str):
        token = json.loads(token)
    if not isinstance(token, dict) or not isinstance(token.get("access_token"), str) or not token["access_token"]:
        raise SystemExit("the value holds no ST session")
    expiry = token.get("expires_at")
    if isinstance(expiry, bool) or not isinstance(expiry, (int, float)) or not math.isfinite(expiry) or expiry <= time.time():
        raise SystemExit("the session has no valid expiry or is expired: sign in again in the browser")
    keep = ("access_token", "refresh_token", "id_token", "token_type", "scope", "expires_at", "expires_in", "session_state")
    return {k: token[k] for k in keep if k in token}


def verify(token: dict) -> dict:
    r = requests.post(ORIGIN + "/api/user_service/login/authenticate", json={"access_token": token["access_token"]}, timeout=30)
    if r.status_code != 200 or not isinstance(r.json(), dict) or not r.json().get("sub"):
        raise SystemExit(f"ST did not validate the session (HTTP {r.status_code})")
    b = requests.get(ORIGIN + "/api/benchmark/boards", headers={"Authorization": "Bearer " + token["access_token"]}, timeout=30)
    return {"authenticate": 200, "boards": b.status_code, "expires_in_min": round((token["expires_at"] - time.time()) / 60)}


def save(token: dict, path: Path) -> None:
    with tempfile.NamedTemporaryFile("w", dir=path.parent, prefix=".stmai_token.", delete=False) as f:
        tmp = Path(f.name); os.chmod(tmp, 0o600); json.dump(token, f)
    os.replace(tmp, path)


if __name__ == "__main__":
    tok = parse_session(sys.stdin.read())
    res = verify(tok)
    save(tok, Path.home() / ".stmai_token")
    print(json.dumps({**res, "saved": str(Path.home() / ".stmai_token")}))
