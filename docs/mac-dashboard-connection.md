# Connect a Mac to the R4 dashboard

The R4 dashboard stays bound to loopback. The Mac reaches it through one
controlled SSH tunnel at <http://127.0.0.1:8000/predict>. Complete the host-key setup
once, then use `asl-glove-site` for normal starts and stops.

## One-time verified SSH setup

The expected R4 ED25519 host-key fingerprint is:

```text
SHA256:VyLZT5k9etfoUrKN6nVDaPYzildRhZhg7ln9aSEgPr8
```

The following setup retrieves only the ED25519 key, requires exactly one
non-comment unique key record, separately verifies its key type, shows its
SHA-256 fingerprint, and aborts on a missing, duplicate, or mismatched result.
If `known_hosts` already contains an entry for `team11.local`, it counts all
unique non-comment key records before separately checking the sole record's
type and fingerprint. It never overwrites or silently trusts an existing key.

```bash
set -euo pipefail

expected_fingerprint="SHA256:VyLZT5k9etfoUrKN6nVDaPYzildRhZhg7ln9aSEgPr8"
scan_file="$(mktemp)"
scan_keys="$(mktemp)"
existing_lookup="$(mktemp)"
existing_keys="$(mktemp)"
trap 'rm -f "$scan_file" "$scan_keys" "$existing_lookup" "$existing_keys"' EXIT

mkdir -p "$HOME/.ssh"
chmod 0700 "$HOME/.ssh"
touch "$HOME/.ssh/known_hosts" "$HOME/.ssh/config"
chmod 0600 "$HOME/.ssh/known_hosts" "$HOME/.ssh/config"

ssh-keyscan -T 5 -t ed25519 team11.local >"$scan_file" 2>/dev/null
awk 'NF && $1 !~ /^#/ { print }' "$scan_file" | sort -u >"$scan_keys"
scan_count="$(wc -l <"$scan_keys" | tr -d '[:space:]')"
if [[ "$scan_count" != "1" ]]; then
  printf 'Expected exactly one non-comment unique key; found %s.\n' \
    "$scan_count" >&2
  exit 1
fi
scan_key_type="$(awk 'NR == 1 { print $2 }' "$scan_keys")"
if [[ "$scan_key_type" != "ssh-ed25519" ]]; then
  printf 'Expected an ED25519 R4 host key; refusing key type %s.\n' \
    "$scan_key_type" >&2
  exit 1
fi

ssh-keygen -lf "$scan_keys" -E sha256
scan_fingerprint="$(ssh-keygen -lf "$scan_keys" -E sha256 | awk '{ print $2 }')"
if [[ "$scan_fingerprint" != "$expected_fingerprint" ]]; then
  printf 'R4 fingerprint mismatch; refusing to trust this host.\n' >&2
  exit 1
fi

if ssh-keygen -F team11.local -f "$HOME/.ssh/known_hosts" >"$existing_lookup"; then
  awk 'NF && $1 !~ /^#/ { print }' "$existing_lookup" |
    sort -u >"$existing_keys"
  existing_count="$(wc -l <"$existing_keys" | tr -d '[:space:]')"
  if [[ "$existing_count" != "1" ]]; then
    printf 'Existing team11.local key set is ambiguous; refusing to change it.\n' >&2
    exit 1
  fi
  existing_key_type="$(awk 'NR == 1 { print $2 }' "$existing_keys")"
  if [[ "$existing_key_type" != "ssh-ed25519" ]]; then
    printf 'Existing team11.local key is not ED25519; refusing to change it.\n' >&2
    exit 1
  fi
  existing_fingerprint="$(
    ssh-keygen -lf "$existing_keys" -E sha256 | awk '{ print $2 }'
  )"
  if [[ "$existing_fingerprint" != "$expected_fingerprint" ]]; then
    printf 'Existing team11.local fingerprint differs; refusing to change it.\n' >&2
    exit 1
  fi
else
  cat "$scan_keys" >>"$HOME/.ssh/known_hosts"
fi
```

Install the following exact SSH config only after the fingerprint check:

```sshconfig
Host asl-r4
  HostName team11.local
  User team11
  IdentityFile ~/.ssh/id_ed25519_codex_pi
  IdentitiesOnly yes
  StrictHostKeyChecking yes
  BatchMode yes
  PasswordAuthentication no
  ConnectTimeout 8
```

Before appending it, inspect `~/.ssh/config`. If any existing `Host` line
already names `asl-r4`, stop and reconcile that block manually rather than
creating conflicting definitions. This check aborts when the alias exists:

```bash
if awk '
  tolower($1) == "host" {
    for (field = 2; field <= NF; field += 1) {
      if (tolower($field) == "asl-r4") {
        found = 1
      }
    }
  }
  END { exit !found }
' "$HOME/.ssh/config"; then
  printf 'Host asl-r4 already exists; inspect it before making changes.\n' >&2
  exit 1
fi

cat >>"$HOME/.ssh/config" <<'EOF'

Host asl-r4
  HostName team11.local
  User team11
  IdentityFile ~/.ssh/id_ed25519_codex_pi
  IdentitiesOnly yes
  StrictHostKeyChecking yes
  BatchMode yes
  PasswordAuthentication no
  ConnectTimeout 8
EOF
chmod 0600 "$HOME/.ssh/known_hosts" "$HOME/.ssh/config"
```

Prove that the verified alias reaches the expected machine:

```bash
remote_hostname="$(ssh asl-r4 'hostname')"
if [[ "$remote_hostname" != "team11" ]]; then
  printf 'Expected hostname team11; received %s.\n' "$remote_hostname" >&2
  exit 1
fi
printf 'Verified R4 hostname: %s\n' "$remote_hostname"
```

## Install the helper after merge

Do this only after the change is merged into the canonical
`/home/team11/asl-glove` checkout. Do not copy the helper from an unmerged
worktree. The helper uses Python 3 to parse the dashboard status response.
Verify that dependency before installation:

```bash
if ! command -v python3 >/dev/null 2>&1; then
  printf 'python3 is required by asl-glove-site.\n' >&2
  exit 1
fi
```

```bash
mkdir -p "$HOME/.local/bin"
scp asl-r4:/home/team11/asl-glove/scripts/asl-glove-site "$HOME/.local/bin/asl-glove-site"
chmod 0755 "$HOME/.local/bin/asl-glove-site"
"$HOME/.local/bin/asl-glove-site" status
```

If `~/.local/bin` is not already on `PATH`, add this to the Mac shell profile
and start a new shell:

```bash
export PATH="$HOME/.local/bin:$PATH"
```

## Normal use

Start the R4 user service idempotently, establish or reuse the tunnel, reject
demo data, verify dashboard health, and open the site:

```bash
asl-glove-site start
```

Skip opening the browser when desired:

```bash
asl-glove-site start --no-open
```

Inspect both tunnel and dashboard health, or close only this controlled tunnel:

```bash
asl-glove-site status
asl-glove-site stop
```

The helper forwards exactly
`127.0.0.1:8000:127.0.0.1:8000`. If another local process owns port 8000, it
stops with a clear error instead of terminating that process.

If the page cannot be reached, inspect the R4 service before changing any IP
address:

```bash
ssh asl-r4 'systemctl --user status asl-glove-dashboard.service --no-pager'
ssh asl-r4 'journalctl --user-unit asl-glove-dashboard.service -n 80 --no-pager'
asl-glove-site status
```

The site URL remains <http://127.0.0.1:8000/> on the Mac even when the R4's
Wi-Fi address changes; `team11.local` and the SSH tunnel handle that change.
