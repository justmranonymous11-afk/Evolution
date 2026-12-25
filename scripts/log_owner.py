#!/usr/bin/env python3
"""Words in the people log that wait for the owner of the server: read them, then show, hide or delete them.

    python3 scripts/log_owner.py                      what waits
    python3 scripts/log_owner.py show 468 470         everybody sees these words
    python3 scripts/log_owner.py hide 471             nobody sees them, they stay stored
    python3 scripts/log_owner.py delete 472           they are gone for good

Entries, places and hashes stay in every case. The key of the owner is read from GENESIS_OWNER_KEY,
the variable the server itself was started with. A server without a key answers only on its own
computer.
"""
import argparse
import json
import os
import sys
import urllib.error
import urllib.request


def ask(server, path, body=None):
    headers = {"Accept": "application/json"}
    key = os.environ.get("GENESIS_OWNER_KEY")
    if key:
        headers["X-Genesis-Owner"] = key
    data = None
    if body is not None:
        data, headers["Content-Type"] = json.dumps(body).encode(), "application/json"
    request = urllib.request.Request(server.rstrip("/") + path, data=data, headers=headers)
    try:
        with urllib.request.urlopen(request, timeout=30) as answer:
            return json.load(answer)
    except urllib.error.HTTPError as e:
        text = e.read().decode("utf-8", "replace")
        try:
            text = json.loads(text)["error"]["text"]
        except (ValueError, KeyError, TypeError):
            pass
        raise SystemExit(f"{path}: {text}") from e
    except urllib.error.URLError as e:
        raise SystemExit(f"no server at {server}: {e.reason}") from e


def plain(text):
    """Without signs that could change the terminal or the direction of writing."""
    return "".join(c if c.isprintable() else " " for c in text)


def waiting(server):
    before, count = None, 0
    while True:
        page = ask(server, "/api/owner/waiting?limit=200" + (f"&before={before}" if before else ""))
        for i in page["items"]:
            count += 1
            words = {k: plain(i["words"][k]) for k in ("name", "text", "signed") if i["words"][k]}
            print(f"{i['seq']:>7}  {i['utc']}  {i['kind']:<9} " + "  ".join(f"{k}: {v}" for k, v in words.items()))
        before = page["next_before"]
        if before is None:
            break
    print(f"{count} waiting" if count else "Nothing waits.")
    # Whoever cuts off or rewrites the end of the log cannot make it fit a hash that was noted elsewhere.
    print(f"The log has {page['log']['entries']} entries, the newest hash is {page['log']['newest_hash']}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("action", nargs="?", choices=["list", "show", "hide", "delete"], default="list")
    ap.add_argument("seq", nargs="*", type=int, help="numbers of the log entries")
    ap.add_argument("--server", default="http://127.0.0.1:8080", help="address of the server (default: %(default)s)")
    a = ap.parse_args()
    if a.action == "list":
        return waiting(a.server)
    if not a.seq:
        ap.error(f"{a.action} needs the number of an entry")
    for seq in a.seq:
        answer = ask(a.server, "/api/owner/words", {"seq": seq, "action": a.action})
        print(f"entry {answer['seq']}: {answer['state']}")
        if answer.get("cleared") is False:
            print("Somebody reads the log just now. The words leave the file as soon as that ends.")


if __name__ == "__main__":
    sys.exit(main())
