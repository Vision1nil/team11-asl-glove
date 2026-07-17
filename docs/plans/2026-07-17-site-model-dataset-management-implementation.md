# Stable Site Startup and Model/Dataset Management Implementation Plan

> **For Claude:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task.

**Goal:** Make the R4 dashboard start reliably through a stable Mac tunnel, and add live-glove-only named datasets plus a safe saved-model library with activation and confirmed permanent deletion.

**Architecture:** Keep Uvicorn private on the R4 loopback interface, run it as a user-level systemd service, and let a Mac helper own the `team11.local` SSH tunnel. Add an append-only dataset revision registry over the existing immutable recording directories, bind new model artifacts to exact dataset revisions, validate legacy models against their referenced recording subsets, and serialize all capture/training/activation/deletion operations through the existing workflow guard. Permanent deletion uses preview tokens, typed confirmation, dependency discovery, a crash-recoverable transaction journal, and automatic empty-dataset creation when the active dataset is removed.

**Tech Stack:** Raspberry Pi OS user systemd, OpenSSH/mDNS, Bash, Python 3.11, FastAPI, WebSocket, Pydantic, scikit-learn Random Forest, immutable JSON/CSV filesystem artifacts, atomic rename, pytest, and the existing offline HTML/CSS/JavaScript dashboard.

---

## 0. Scope and Execution Rules

- Execute every repository edit, test, commit, and push on the R4.
- Use an isolated R4 worktree for implementation.
- Keep the live path real:
  flex sensors -> ESP32 -> USB serial -> R4 -> FastAPI/WebSocket -> dashboard.
- Do not change `WEB_HOST` from `127.0.0.1`.
- Do not silently start demo data.
- Preserve every recording and model artifact present at the migration freeze point.
  The planning snapshot is 39 recordings and four model artifacts, but the migration
  must discover and preserve the live counts rather than assuming they stayed fixed.
- Keep recording contents immutable. Only the explicitly confirmed dataset-delete
  transaction may remove recording directories.
- Keep A/B/C, the current ten-feature static model contract, three-second capture, and
  recording-level train/test splitting unchanged.
- Do not implement dataset upload, `outputs.zip` integration, CSV mapping, resampling,
  external model loading, IMU behavior, new labels, automatic retraining, React, cloud
  hosting, or user accounts.

## 1. Required Preflight

Run from the R4 before Task 1:

```bash
cd /home/team11/asl-glove
git fetch origin
git status --short --branch
git worktree list
```

Create an implementation worktree from the merged planning branch after this plan is
approved and merged:

```bash
git worktree add \
  /home/team11/.config/superpowers/worktrees/asl-glove/model-dataset-management \
  -b feature/model-dataset-management \
  origin/main
cd /home/team11/.config/superpowers/worktrees/asl-glove/model-dataset-management
```

Use the existing R4 virtual environment without copying or reinstalling it, but force
Python to import source from the implementation worktree. Run this once in every
implementation shell:

```bash
export PATH="/home/team11/asl-glove/.venv/bin:$PATH"
export PYTHONPATH="$PWD/src"
python -c 'import pathlib, asl_glove; expected = pathlib.Path.cwd() / "src" / "asl_glove"; actual = pathlib.Path(asl_glove.__file__).resolve().parent; assert actual == expected.resolve(), (actual, expected)'
pytest -q
```

Every worktree command below assumes those exports remain active. Never run
`pip install -e` against the shared live virtual environment. Expected baseline at
planning time: `294 passed, 1 warning`.

## 2. Delivery Checkpoints

### Checkpoint A — startup is stable

Tasks 1-3 complete. The service and Mac helper are syntax-checked and tested with
fakes. The post-merge rollout in Task 17 proves the dashboard starts as an R4 user
service, remains loopback-only, and is reachable through `team11.local` without a
numeric IP.

### Checkpoint B — data/model migration is lossless

Tasks 4-6 complete. Fixture migration proves that every pre-existing recording and
model is represented under `legacy-abc`, hashes and predictions are unchanged, and no
deletion path is enabled yet. Task 17 repeats that proof against the migration-time
live snapshot.

### Checkpoint C — normal management works

Tasks 7-11 complete. Users can create/select datasets, collect/train, list/activate old
or new models, and predict with the explicitly active model.

### Checkpoint D — destructive management is safe

Tasks 12-15 complete. Individual model deletion and dataset cascade deletion are
transactional, confirmed, recoverable across injected failures, and verified on the R4.

---

## Task 1: Freeze Existing Runtime and Legacy Artifact Behavior

**Files:**

- Create: `tests/fixtures/legacy_runtime/expected.json`
- Create: `tests/legacy_runtime_fixtures.py`
- Modify: `tests/test_dataset.py`
- Modify: `tests/test_model_artifacts.py`
- Modify: `tests/test_workflows.py`

**Step 1: Write failing compatibility tests**

Build a small synthetic on-disk runtime with valid three-second/30-row A/B/C recordings,
nested v1 model recording-ID sets, and one active pointer. Commit only the synthetic
fixture recipe and literal expected hashes/feature values. Do not copy real recording
IDs, sensor CSV rows, model bytes, or runtime manifests into Git.

Tests must pin:

- the existing all-recording fingerprint algorithm against the synthetic files;
- existing feature names/order and ten-feature count;
- current model status/prediction behavior;
- current failure behavior for a missing or mutated referenced recording.

Do not generate expected hashes inside assertions. Exact live R4 counts, IDs, hashes,
and model subsets are rollout evidence for Task 17, not unit-test fixtures.

**Step 2: Run RED**

```bash
/home/team11/asl-glove/.venv/bin/pytest \
  tests/test_dataset.py \
  tests/test_model_artifacts.py \
  tests/test_workflows.py -q
```

Expected: failures because the synthetic legacy fixture builder and literal golden
values do not exist.

**Step 3: Add fixture readers only**

Do not change production behavior. Commit synthetic fixture data and minimal test
helpers.
Subset-fingerprint behavior is introduced only after the scoped scanner exists in
Task 4.

**Step 4: Run GREEN and the complete suite**

```bash
/home/team11/asl-glove/.venv/bin/pytest \
  tests/test_dataset.py \
  tests/test_model_artifacts.py \
  tests/test_workflows.py -q
/home/team11/asl-glove/.venv/bin/pytest -q
```

**Step 5: Commit**

```bash
git add tests
git commit -m "test: freeze legacy dataset and model behavior"
```

## Task 2: Add the R4 User-Level Dashboard Service

**Files:**

- Create: `deploy/systemd/asl-glove-dashboard.service`
- Create: `scripts/install_dashboard_service.sh`
- Create: `tests/test_operational_scripts.py`
- Modify: `README.md`
- Modify: `tests/test_package_assets.py`

**Step 1: Write failing service/template tests**

Require the checked unit to contain:

```ini
[Unit]
Description=Team 11 ASL glove dashboard

[Service]
Type=simple
WorkingDirectory=/home/team11/asl-glove
ExecStart=/home/team11/asl-glove/.venv/bin/python /home/team11/asl-glove/scripts/run_dashboard.py
Restart=on-failure
RestartSec=3

[Install]
WantedBy=default.target
```

Also require:

- no `0.0.0.0`;
- no demo flag;
- no root/system service path;
- installer uses `systemctl --user`;
- installer is idempotent and supports `--dry-run`;
- installer never overwrites `.env`.

**Step 2: Run RED**

```bash
/home/team11/asl-glove/.venv/bin/pytest \
  tests/test_operational_scripts.py \
  tests/test_package_assets.py -q
```

**Step 3: Implement the template and installer**

The installer:

1. verifies it is running as `team11`;
2. verifies the repository path and `.venv`;
3. installs the unit to `~/.config/systemd/user/`;
4. runs `systemctl --user daemon-reload`;
5. enables and starts the unit;
6. prints status and journal commands.

Do not modify `scripts/run_dashboard.py`; its existing host/port behavior is correct.

**Step 4: Verify syntax and tests**

```bash
bash -n scripts/install_dashboard_service.sh
systemd-analyze --user verify deploy/systemd/asl-glove-dashboard.service
/home/team11/asl-glove/.venv/bin/pytest \
  tests/test_operational_scripts.py \
  tests/test_package_assets.py -q
```

**Step 5: Commit**

```bash
git add deploy/systemd scripts/install_dashboard_service.sh \
  tests/test_operational_scripts.py tests/test_package_assets.py README.md
git commit -m "feat: run the dashboard as an R4 user service"
```

## Task 3: Add the Stable Mac Tunnel Helper

**Files:**

- Create: `scripts/asl-glove-site`
- Create: `docs/mac-dashboard-connection.md`
- Modify: `tests/test_operational_scripts.py`
- Modify: `README.md`

**Step 1: Write failing helper-contract tests**

Require:

- subcommands `start`, `stop`, and `status`;
- default host alias `asl-r4`;
- stable hostname documentation for `team11.local`;
- local forward `127.0.0.1:8000:127.0.0.1:8000`;
- `ExitOnForwardFailure=yes`;
- bounded server-alive options;
- a deterministic SSH control socket;
- idempotent service start;
- `/api/status` health verification;
- rejection when status reports simulated/demo source;
- clear local-port-conflict message;
- no `StrictHostKeyChecking=no`;
- `--no-open` for tests/headless use.

**Step 2: Run RED**

```bash
/home/team11/asl-glove/.venv/bin/pytest tests/test_operational_scripts.py -q
```

**Step 3: Implement the smallest Mac helper**

Conceptual `start` flow:

```bash
ssh asl-r4 'systemctl --user start asl-glove-dashboard.service'
ssh -M -S "$CONTROL_SOCKET" -fN \
  -o ExitOnForwardFailure=yes \
  -o ServerAliveInterval=30 \
  -o ServerAliveCountMax=3 \
  -L 127.0.0.1:8000:127.0.0.1:8000 \
  asl-r4
curl --fail --max-time 5 http://127.0.0.1:8000/api/status
open http://127.0.0.1:8000/predict
```

The documentation supplies this verified SSH configuration shape:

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

Document this one-time Mac setup before the alias is used:

1. retrieve only the `team11.local` ED25519 key into a temporary file with
   `ssh-keyscan -T 5 -t ed25519 team11.local`;
2. display its fingerprint with `ssh-keygen -lf`;
3. require an exact match with the independently verified R4 fingerprint
   `SHA256:VyLZT5k9etfoUrKN6nVDaPYzildRhZhg7ln9aSEgPr8`;
4. abort on zero, multiple, or mismatched keys;
5. append the exact verified key to `~/.ssh/known_hosts`, then install the `Host asl-r4`
   block in `~/.ssh/config` with mode `0600`;
6. prove `ssh asl-r4 'hostname'` returns `team11`.

Never accept an unknown key automatically and never document
`StrictHostKeyChecking=no`.

The documentation gives a copy/paste verification block equivalent to:

```bash
key_file="$(mktemp)"
trap 'rm -f "$key_file"' EXIT
ssh-keyscan -T 5 -t ed25519 team11.local 2>/dev/null | sort -u > "$key_file"
test "$(grep -c '^[^#]' "$key_file")" -eq 1
test "$(ssh-keygen -lf "$key_file" -E sha256 | awk '{print $2}')" = \
  "SHA256:VyLZT5k9etfoUrKN6nVDaPYzildRhZhg7ln9aSEgPr8"
mkdir -p "$HOME/.ssh"
chmod 0700 "$HOME/.ssh"
touch "$HOME/.ssh/known_hosts"
chmod 0600 "$HOME/.ssh/known_hosts"
if ssh-keygen -F team11.local -f "$HOME/.ssh/known_hosts" >/dev/null; then
  echo "team11.local already pinned; verify its stored fingerprint before continuing"
else
  cat "$key_file" >> "$HOME/.ssh/known_hosts"
fi
```

If an entry already exists, the guide extracts it to a temporary file and applies the
same exact fingerprint assertion; it never overwrites or silently trusts it.

The helper must:

- check a live control master with `ssh -S "$CONTROL_SOCKET" -O check asl-r4`;
- reuse a healthy master without creating another tunnel;
- remove a socket only after `-O check` proves it is stale;
- distinguish a stale socket from an unrelated process occupying local port 8000;
- start the service, then retry `/api/status` for a bounded period;
- parse the JSON value of `source.simulated` rather than grepping text;
- close only a newly created tunnel if startup/health validation fails;
- implement `stop` through `ssh -S "$CONTROL_SOCKET" -O exit asl-r4`.

Tests place fake `ssh`, `curl`, `open`, and port-inspection commands first on `PATH` and
assert healthy reuse, stale-socket cleanup, port conflict, timeout cleanup, simulated
source rejection, and stop behavior.

**Step 4: Run syntax/static tests**

```bash
bash -n scripts/asl-glove-site
/home/team11/asl-glove/.venv/bin/pytest tests/test_operational_scripts.py -q
```

**Step 5: Document but defer Mac installation**

The checked documentation includes these post-merge operator actions:

```bash
mkdir -p "$HOME/.local/bin"
scp asl-r4:/home/team11/asl-glove/scripts/asl-glove-site \
  "$HOME/.local/bin/asl-glove-site"
chmod 0755 "$HOME/.local/bin/asl-glove-site"
"$HOME/.local/bin/asl-glove-site" status
```

It also shows how to add `~/.local/bin` to `PATH` if needed. Do not copy the helper from
an unmerged worktree; Task 17 installs the merged canonical version.

**Step 6: Commit**

```bash
git add scripts/asl-glove-site docs/mac-dashboard-connection.md \
  tests/test_operational_scripts.py README.md
git commit -m "feat: connect to the R4 dashboard by stable hostname"
```

## Task 4: Make Dataset Scanning Revision-Scoped

**Files:**

- Modify: `src/asl_glove/dataset.py`
- Modify: `tests/test_dataset.py`

**Step 1: Write failing scoped-catalog tests**

Add a public helper:

```python
def scan_recording_ids(
    data_root: str | Path,
    recording_ids: Sequence[str],
    profile: CalibrationProfile = LEAN_FULL_RANGE_ADC_PROFILE,
) -> DatasetCatalog: ...
```

Require:

- only exact referenced IDs are loaded;
- path traversal and symlink recording dirs are rejected;
- missing, duplicate, malformed, wrong-label, wrong-calibration, and wrong-sample-count
  recordings are visible issues;
- fingerprint semantics for an all-v1 catalog remain unchanged;
- unrelated recordings outside the ID set do not change the scoped fingerprint;
- one recording cannot be selected twice;
- catalog order remains deterministic.

**Step 2: Run RED**

```bash
/home/team11/asl-glove/.venv/bin/pytest tests/test_dataset.py -q
```

**Step 3: Refactor without changing global compatibility**

Keep `scan_dataset(root)` for backward compatibility and implement it using the shared
validated scanner. Dataset-registry consumers added next always call the ID-scoped
function.

**Step 4: Run GREEN**

```bash
/home/team11/asl-glove/.venv/bin/pytest tests/test_dataset.py -q
```

**Step 5: Commit**

```bash
git add src/asl_glove/dataset.py tests/test_dataset.py
git commit -m "feat: scan exact dataset recording revisions"
```

## Task 5: Add Safe Dataset Metadata and Revision Storage

**Files:**

- Create: `src/asl_glove/dataset_registry.py`
- Create: `src/asl_glove/runtime_lock.py`
- Create: `tests/test_dataset_registry.py`
- Create: `tests/test_runtime_lock.py`
- Modify: `src/asl_glove/settings.py`
- Modify: `tests/test_settings.py`
- Modify: `.env.example`

**Step 1: Write failing domain tests**

Define validated immutable types:

```python
@dataclass(frozen=True, slots=True)
class DatasetMetadata:
    dataset_id: str
    display_name: str
    created_at: datetime
    source: Literal["live_glove"]
    labels: tuple[str, str, str]


@dataclass(frozen=True, slots=True)
class DatasetRevision:
    dataset_id: str
    revision_id: str
    parent_revision_id: str | None
    created_at: datetime
    recording_ids: tuple[str, ...]
    counts: tuple[int, int, int]
    data_fingerprint: str
    revision_sha256: str
```

Test:

- safe dataset IDs and bounded nonblank display names;
- labels exactly A/B/C;
- UTC-aware timestamps;
- sorted unique recording IDs;
- counts match the Task 4 scoped recording catalog;
- `data_fingerprint` exactly preserves the existing `dataset._fingerprint` algorithm
  over the scoped recording contents for v1 model compatibility;
- `revision_sha256` separately hashes canonical revision membership/metadata and binds
  `revision_id` plus `current.json`;
- immutable no-clobber metadata/revision publication;
- atomic hash-bound `current.json`;
- absolute/non-symlink `DATASET_ROOT`;
- rejection of traversal, symlink components, unexpected file types, malformed JSON,
  pointer/hash mismatch, wrong parent, duplicate dataset IDs, and cross-dataset
  ownership.

Ownership is evaluated across the union of every historical revision. The same recording
may appear in many revisions of one dataset, but it may never appear under two dataset
IDs. A future exclusion removes membership from the current revision; it does not
release ownership or remove the recording from a later cascade plan.

Add a cross-process advisory lock at an absolute, non-symlink runtime path. Tests prove:

- one dashboard process holds the lock for its lifetime;
- a second dashboard/manual launcher fails clearly;
- the migration CLI cannot apply while the dashboard holds the lock;
- stale process exit releases the kernel lock;
- lock-file traversal/symlinks are rejected.

**Step 2: Run RED**

```bash
/home/team11/asl-glove/.venv/bin/pytest \
  tests/test_dataset_registry.py \
  tests/test_runtime_lock.py \
  tests/test_settings.py -q
```

**Step 3: Implement safe storage primitives**

Add:

```python
def create_dataset(root: Path, display_name: str) -> DatasetMetadata: ...
def load_dataset(root: Path, dataset_id: str) -> LoadedDataset: ...
def list_datasets(root: Path) -> DatasetCatalog: ...
def append_recording(
    dataset_root: Path,
    data_root: Path,
    dataset_id: str,
    recording_id: str,
    profile: CalibrationProfile,
) -> DatasetRevision: ...
def inspect_recording_ownership(root: Path) -> RecordingOwnership: ...
```

`append_recording` reloads the full proposed membership through Task 4's exact-ID
scanner; it never tries to update a content fingerprint from only the new row/object.

Add:

```python
class RuntimeProcessLock:
    @classmethod
    def acquire(cls, path: Path, purpose: str) -> RuntimeProcessLock: ...
```

The dashboard later holds this lock for its entire process lifetime. Migration and
other mutating maintenance CLIs take the same exclusive lock before scanning or
writing, so an `asyncio.Lock` is never treated as cross-process protection.

If `DATASET_ROOT` is absent from an old `.env`, derive the backward-compatible absolute
default `DATA_ROOT.parent / "datasets"`. Check it into `.env.example` explicitly.

**Step 4: Run GREEN**

```bash
/home/team11/asl-glove/.venv/bin/pytest \
  tests/test_dataset_registry.py \
  tests/test_runtime_lock.py \
  tests/test_settings.py -q
/home/team11/asl-glove/.venv/bin/ruff check \
  src/asl_glove/dataset_registry.py \
  src/asl_glove/runtime_lock.py \
  src/asl_glove/settings.py \
  tests/test_dataset_registry.py \
  tests/test_runtime_lock.py \
  tests/test_settings.py
```

**Step 5: Commit**

```bash
git add src/asl_glove/dataset_registry.py src/asl_glove/runtime_lock.py \
  src/asl_glove/settings.py tests/test_dataset_registry.py \
  tests/test_runtime_lock.py tests/test_settings.py .env.example
git commit -m "feat: store named dataset revisions"
```

## Task 6: Add an Idempotent Legacy Runtime Migration

**Files:**

- Create: `src/asl_glove/dataset_migration.py`
- Create: `scripts/migrate_dataset_registry.py`
- Create: `tests/test_dataset_migration.py`
- Modify: `tests/test_model_artifacts.py`
- Modify: `README.md`

**Step 1: Write failing dry-run and apply tests**

Given a small synthetic nested legacy fixture, require:

- dry-run discovers and reports every recording/model/current pointer without writing;
- the same code accepts a valid fixture with additional recordings/models and reports
  the discovered values rather than comparing with hard-coded production counts;
- apply synthesizes one exact immutable revision for every distinct historical v1
  model recording set, plus the full current set if no model already represents it;
- each v1 model maps to the revision whose recording IDs and existing v1
  `data_fingerprint` match exactly;
- its current `legacy-abc` revision is the complete recording set and its current-model
  pointer remains byte-identical;
- apply does not move or rewrite recording directories;
- apply does not rewrite model manifests/model bytes/current pointer;
- all legacy model recording IDs belong to `legacy-abc`;
- every model subset fingerprint matches through the Task 4 scoped scanner;
- an older artifact stays compatible when unrelated newer recordings exist;
- ambiguous provenance, a model set outside the full catalog, fingerprint mismatch, or
  non-reconstructible ordering blocks before publication;
- dry-run and apply require the Task 4 cross-process runtime lock, and apply fails while
  any dashboard/manual server holds it;
- a second apply is a no-op with the same report;
- partial/malformed/tampered/duplicate runtime blocks before any publish;
- interruption before the final pointer leaves a recoverable, non-active staging area.

**Step 2: Run RED**

```bash
/home/team11/asl-glove/.venv/bin/pytest \
  tests/test_dataset_migration.py \
  tests/test_model_artifacts.py -q
```

**Step 3: Implement explicit migration**

CLI:

```bash
python scripts/migrate_dataset_registry.py \
  --data-root /home/team11/asl-glove-runtime/recordings \
  --dataset-root /home/team11/asl-glove-runtime/datasets \
  --model-root /home/team11/asl-glove-runtime/models \
  --dry-run
```

Require `--apply` for mutation. Never auto-migrate silently during dashboard startup.

Artifact-schema-v1 models are associated with `legacy-abc` through a compatibility
index keyed by exact recording-ID set plus the unchanged v1 data fingerprint. Their
immutable manifests remain byte-for-byte unchanged. For the verified live snapshot the
mapping is:

```text
model-20260717T063857-3346c609db44 -> 18-recording revision
model-20260717T064118-654eeeb8bd29 -> 24-recording revision
model-20260717T064222-50c3e254dac7 -> 27-recording revision
model-20260717T151140-1bd61f4bb46b -> 39-recording revision (active)
```

The live IDs/counts above are a verified Task 17 rollout expectation, not a committed
unit fixture or hard-coded migration limit. The CLI discovers the freeze-point runtime
and refuses unexplained differences.

**Step 4: Run GREEN**

```bash
/home/team11/asl-glove/.venv/bin/pytest \
  tests/test_dataset_migration.py \
  tests/test_model_artifacts.py -q
```

**Step 5: Commit**

```bash
git add src/asl_glove/dataset_migration.py scripts/migrate_dataset_registry.py \
  tests/test_dataset_migration.py tests/test_model_artifacts.py README.md
git commit -m "feat: bootstrap the legacy A B C dataset"
```

## Task 7: Bind Collection Sessions and Captures to the Active Dataset

**Files:**

- Create: `src/asl_glove/capture_journal.py`
- Create: `tests/test_capture_journal.py`
- Modify: `src/asl_glove/launcher.py`
- Modify: `src/asl_glove/web.py`
- Modify: `src/asl_glove/workflows.py`
- Modify: `src/asl_glove/recording.py`
- Modify: `tests/test_launcher.py`
- Modify: `tests/test_workflows.py`
- Modify: `tests/test_workflow_web.py`

**Step 1: Write failing workflow tests**

Require:

- coordinator loads an explicit dataset registry and active dataset;
- no registry produces `dataset_migration_required`, not an implicit migration;
- creating a session records the active dataset ID/revision;
- switching active dataset invalidates the current session;
- training capture rejects a session from another dataset;
- successful capture appends a new immutable dataset revision;
- failure before recording-directory publication cleans private temporary state and
  does not change membership; failure after publication must finish exact journaled
  registration immediately or keep the app unavailable until startup recovery does;
- a durable capture intent containing recording ID, dataset ID, parent revision, label,
  and session is fsynced before raw publication;
- recovery before application initialization handles interruption before/after the
  intent write, temporary recording write, recording-directory publish, revision
  publish, and intent completion;
- a published-but-unregistered recording is idempotently attached to the intended
  dataset, never guessed from the active pointer;
- new recording metadata stores its dataset ID while old recording metadata remains
  backward compatible through the migration map;
- `GET /api/dataset` remains the compact active-dataset payload expected by the existing
  Train page;
- validation, context snapshot, busy-state publication, and task creation occur in one
  acquisition of the async operation guard;
- barrier/interleaving tests cover capture vs dataset activation here; Task 11 adds
  prediction vs model activation and Task 14 adds training vs deletion;
- REST catalog reads use an immutable cached committed snapshot or take the same guard,
  so a thread performing staged filesystem work cannot leak half-committed state;
- the process-lifetime runtime lock is acquired before recovery/scanning; a second
  server fails before touching runtime state.

**Step 2: Run RED**

```bash
/home/team11/asl-glove/.venv/bin/pytest \
  tests/test_capture_journal.py \
  tests/test_launcher.py \
  tests/test_workflows.py \
  tests/test_workflow_web.py -q
```

**Step 3: Implement active-dataset binding**

At operation start, acquire the operation guard once and, without releasing it between
checks, validate the request, snapshot:

```python
DatasetOperationContext(
    dataset_id=active.metadata.dataset_id,
    revision_id=active.revision.revision_id,
    session_id=current_session,
)
```

then publish the busy state/task plus an opaque ownership token. Hold logical operation
ownership until the task commits or rolls back. Never check session/not-busy outside
this critical section and then reacquire later.

Capture publication order:

1. allocate a recording ID and fsync a capture-intent journal plus its directory;
2. collect into a private temporary recording directory;
3. validate and fsync every recording file and the temporary directory;
4. atomically publish the recording directory and fsync the recordings root;
5. append/publish the intended dataset revision and fsync registry directories;
6. mark the intent committed, fsync, then remove it and fsync its directory.

Recovery runs after the process lock but before `WorkflowCoordinator` performs any disk
scan. Refactor disk-loading work out of `WorkflowCoordinator.__init__` into the guarded
startup initializer. Recovery either removes an unpublished temporary recording or
finishes registration in the exact journaled dataset. It is idempotent and blocks
startup on malformed/ambiguous state.

**Step 4: Run GREEN**

```bash
/home/team11/asl-glove/.venv/bin/pytest \
  tests/test_capture_journal.py \
  tests/test_launcher.py \
  tests/test_workflows.py \
  tests/test_workflow_web.py -q
```

**Step 5: Commit**

```bash
git add src/asl_glove/capture_journal.py src/asl_glove/launcher.py \
  src/asl_glove/web.py src/asl_glove/workflows.py src/asl_glove/recording.py \
  tests/test_capture_journal.py tests/test_launcher.py \
  tests/test_workflows.py tests/test_workflow_web.py
git commit -m "feat: collect into the active named dataset"
```

## Task 8: Add Dataset List, Create, and Activation APIs

**Files:**

- Modify: `src/asl_glove/dataset_registry.py`
- Modify: `src/asl_glove/workflows.py`
- Modify: `src/asl_glove/web.py`
- Modify: `tests/test_dataset_registry.py`
- Modify: `tests/test_workflows.py`
- Modify: `tests/test_workflow_web.py`

**Step 1: Write failing API tests**

Routes:

```text
GET  /api/datasets
POST /api/datasets
PUT  /api/datasets/active
```

Strict bodies:

```python
class CreateDatasetRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    display_name: str


class ActivateDatasetRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    dataset_id: str
```

Test:

- deterministic newest-first list with active flag/counts;
- valid creation returns 201, creates empty revision, and activates;
- creation during capture/training/prediction returns 409 and creates no dataset
  directory, pointer change, or session change;
- blank/oversized/invalid text returns 422;
- activation of missing ID returns 404;
- activation while any workflow runs returns 409;
- activation invalidates current session;
- active model is not changed by dataset activation;
- full catalog is REST-only, not added to each 50 Hz WebSocket payload.

**Step 2: Run RED**

```bash
/home/team11/asl-glove/.venv/bin/pytest \
  tests/test_dataset_registry.py \
  tests/test_workflows.py \
  tests/test_workflow_web.py -q
```

**Step 3: Implement minimal APIs and coordinator methods**

Add:

```python
def datasets_payload(self) -> dict[str, object]: ...
async def create_dataset(self, display_name: object) -> DatasetMetadata: ...
async def activate_dataset(self, dataset_id: object) -> DatasetMetadata: ...
```

Patch compact WebSocket state with active dataset ID/name/revision/counts and a
`dataset_catalog_revision` token that tells the client to refetch REST.

**Step 4: Run GREEN**

```bash
/home/team11/asl-glove/.venv/bin/pytest \
  tests/test_dataset_registry.py \
  tests/test_workflows.py \
  tests/test_workflow_web.py -q
```

**Step 5: Commit**

```bash
git add src/asl_glove/dataset_registry.py src/asl_glove/workflows.py \
  src/asl_glove/web.py tests/test_dataset_registry.py \
  tests/test_workflows.py tests/test_workflow_web.py
git commit -m "feat: create and select training datasets"
```

## Task 9: Add the Train-Page Dataset Workspace

**Files:**

- Modify: `src/asl_glove/static/train.html`
- Modify: `src/asl_glove/static/train.js`
- Modify: `src/asl_glove/static/workflow.js`
- Modify: `src/asl_glove/static/styles.css`
- Modify: `tests/test_static_dashboard.py`

**Step 1: Write failing static/UI contract tests**

Require IDs for:

- dataset selector;
- active dataset name/revision/counts;
- new-dataset form/dialog;
- `Use dataset`;
- `Delete dataset` placeholder disabled until Task 14;
- session-invalidated message;
- catalog loading/error/empty states.

Require JavaScript to:

- fetch `GET /api/datasets`;
- create through `POST /api/datasets`;
- activate through `PUT /api/datasets/active`;
- refetch on `dataset_catalog_revision` change;
- require explicit activation;
- never invent counts or mutate server state locally;
- avoid polling, external assets, React, gradients, and client-owned workflow timing.

**Step 2: Run RED**

```bash
/home/team11/asl-glove/.venv/bin/pytest tests/test_static_dashboard.py -q
```

**Step 3: Implement the restrained workspace**

Keep the existing recording controls and A/B/C selector. Dataset switching resets the
visible session and instructs the operator to create a new session.

**Step 4: Run GREEN**

```bash
/home/team11/asl-glove/.venv/bin/pytest \
  tests/test_static_dashboard.py \
  tests/test_workflow_web.py -q
```

**Step 5: Commit**

```bash
git add src/asl_glove/static tests/test_static_dashboard.py
git commit -m "feat: manage active datasets on the Train page"
```

## Task 10: List Models and Validate Historical Subsets Safely

**Files:**

- Modify: `src/asl_glove/model_artifacts.py`
- Modify: `src/asl_glove/dataset.py`
- Modify: `src/asl_glove/workflows.py`
- Modify: `src/asl_glove/web.py`
- Modify: `tests/test_model_artifacts.py`
- Modify: `tests/test_dataset.py`
- Modify: `tests/test_workflows.py`
- Modify: `tests/test_workflow_web.py`

**Step 1: Write failing catalog tests**

Add:

```python
@dataclass(frozen=True, slots=True)
class ModelCatalogEntry:
    model_id: str
    created_at: str | None
    active: bool
    status: str
    code: str
    message: str
    activation_allowed: bool
    dataset_id: str | None
    dataset_revision_id: str | None
    dataset_counts: tuple[int, int, int] | None
    metrics: EvaluationMetrics | None
```

Require:

- enumeration only of direct safe model directories;
- `current.json`, temporary directories, transaction dirs, and unrelated files skipped
  or surfaced appropriately;
- metadata list never calls `joblib.load`;
- newest-first deterministic order;
- active flag from a hash-validated pointer;
- v1 models map to their exact synthesized `legacy-abc` revision by recording IDs and
  unchanged data fingerprint;
- unrelated newer recordings do not stale an older model;
- missing/mutated referenced recording blocks activation;
- symlink/traversal/non-regular/tampered manifest/model hash/runtime/calibration/feature
  incompatibility is visible and non-activatable;
- one broken entry does not hide valid entries.

**Step 2: Run RED**

```bash
/home/team11/asl-glove/.venv/bin/pytest \
  tests/test_model_artifacts.py \
  tests/test_dataset.py \
  tests/test_workflows.py \
  tests/test_workflow_web.py -q
```

**Step 3: Implement safe inspection**

Add:

```python
def inspect_model(
    root: Path,
    model_id: str,
    dataset_resolver: DatasetResolver,
    profile: CalibrationProfile,
) -> ModelCatalogEntry: ...


def list_models(
    root: Path,
    dataset_resolver: DatasetResolver,
    profile: CalibrationProfile,
) -> ModelCatalog: ...
```

Refactor current-model inspection to share these validators. Verify model-byte hash but
do not unpickle while listing.

Add:

```text
GET /api/models
```

Do not send the entire catalog through WebSocket.

**Step 4: Run GREEN**

```bash
/home/team11/asl-glove/.venv/bin/pytest \
  tests/test_model_artifacts.py \
  tests/test_dataset.py \
  tests/test_workflows.py \
  tests/test_workflow_web.py -q
```

**Step 5: Commit**

```bash
git add src/asl_glove/model_artifacts.py src/asl_glove/dataset.py \
  src/asl_glove/workflows.py src/asl_glove/web.py \
  tests/test_model_artifacts.py tests/test_dataset.py \
  tests/test_workflows.py tests/test_workflow_web.py
git commit -m "feat: list compatible historical models"
```

## Task 11: Publish Dataset-Bound Models and Support Activation

**Files:**

- Modify: `src/asl_glove/model_artifacts.py`
- Modify: `src/asl_glove/workflows.py`
- Modify: `src/asl_glove/web.py`
- Modify: `src/asl_glove/static/train.html`
- Modify: `src/asl_glove/static/train.js`
- Modify: `src/asl_glove/static/predict.html`
- Modify: `src/asl_glove/static/predict.js`
- Modify: `src/asl_glove/static/styles.css`
- Modify: `tests/test_model_artifacts.py`
- Modify: `tests/test_workflows.py`
- Modify: `tests/test_workflow_web.py`
- Modify: `tests/test_static_dashboard.py`

**Step 1: Write failing artifact-v2 and activation tests**

New artifact manifests add:

```json
{
  "artifact_schema_version": 2,
  "dataset": {
    "dataset_id": "dataset-...",
    "revision_id": "revision-...",
    "data_fingerprint": "...",
    "revision_sha256": "...",
    "recording_ids": [],
    "counts": {"A": 0, "B": 0, "C": 0}
  }
}
```

Require dual v1/v2 reading without rewriting v1.

Activation tests:

- missing ID -> 404;
- invalid ID -> 422;
- busy workflow -> 409;
- incompatible/stale/tampered -> 409 without pointer change;
- valid candidate validates structure/hashes/provenance before exactly one
  `joblib.load`;
- exact RF type/classes/feature count/order validated after load;
- pointer activation is atomic/cancellation-safe;
- prediction in progress cannot switch model;
- barrier tests prove prediction validation/context snapshot/task publication cannot
  interleave with activation;
- successful response and prediction state contain exact model ID.

**Step 2: Run RED**

```bash
/home/team11/asl-glove/.venv/bin/pytest \
  tests/test_model_artifacts.py \
  tests/test_workflows.py \
  tests/test_workflow_web.py \
  tests/test_static_dashboard.py -q
```

**Step 3: Implement artifact v2 and activation**

Route:

```text
PUT /api/models/active
```

Strict body:

```python
class ActivateModelRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    model_id: str
```

Training snapshots the active dataset revision once and passes its identity to
`publish_model`.

UI:

- Saved models table on Train;
- compact selector on Predict;
- explicit `Use model`/`Activate model`;
- creation time, dataset, counts, accuracy, macro F1, compatibility;
- exact model ID on every prediction result;
- no activation merely from changing selection.

**Step 4: Run GREEN**

```bash
/home/team11/asl-glove/.venv/bin/pytest \
  tests/test_model_artifacts.py \
  tests/test_workflows.py \
  tests/test_workflow_web.py \
  tests/test_static_dashboard.py -q
```

**Step 5: Commit**

```bash
git add src/asl_glove/model_artifacts.py src/asl_glove/workflows.py \
  src/asl_glove/web.py src/asl_glove/static \
  tests/test_model_artifacts.py tests/test_workflows.py \
  tests/test_workflow_web.py tests/test_static_dashboard.py
git commit -m "feat: activate dataset-bound saved models"
```

## Task 12: Add Crash-Recoverable Deletion Transactions

**Files:**

- Create: `src/asl_glove/deletion.py`
- Create: `tests/test_deletion_transactions.py`
- Modify: `src/asl_glove/filesystem.py`
- Modify: `src/asl_glove/launcher.py`
- Modify: `tests/test_launcher.py`
- Modify: `tests/test_workflow_web.py`
- Modify: `tests/test_package_assets.py`

**Step 1: Write failing transaction-state tests**

Define phases:

```text
prepared -> staged -> pointers_committed -> purge_committed
```

Test:

- transaction root is absolute, real, and on the same filesystem as data/models;
- all candidate paths are direct validated children of configured roots;
- symlink/traversal/root/outside-root/duplicate paths rejected;
- journal is immutable per phase and hash chained;
- staging uses atomic rename, not copy/delete;
- every journal write, target rename, pointer replacement, replacement-dataset publish,
  unlink, and purge is followed by `fsync` of the file (when applicable) and every
  affected containing directory;
- failure before pointer commit restores staged objects;
- failure after pointer commit completes purge on recovery;
- failure after each individual target rename and after each individual pointer
  replacement recovers to one valid externally visible state;
- recovery is idempotent;
- unexpected/malformed journals block destructive operations;
- recursive purge never follows symlinks;
- a transaction ID cannot be reused;
- no user-visible “trash”/restore route is created.

Add launcher tests proving the startup order is process lock -> deletion recovery ->
capture-intent recovery -> dataset/model registry initialization -> route availability.
Move any remaining coordinator filesystem scans out of `__init__`. A malformed journal,
failed recovery, or failed durability operation must keep the application in an
explicit unavailable state; startup must not continue with guessed pointers.

**Step 2: Run RED**

```bash
/home/team11/asl-glove/.venv/bin/pytest \
  tests/test_deletion_transactions.py \
  tests/test_launcher.py \
  tests/test_workflow_web.py \
  tests/test_package_assets.py -q
```

**Step 3: Implement minimal transaction engine**

Suggested interface:

```python
class DeletionTransaction:
    @classmethod
    def prepare(
        cls,
        transaction_root: Path,
        targets: Sequence[DeletionTarget],
        pointer_updates: Sequence[PointerUpdate],
    ) -> DeletionTransaction: ...

    def execute(self) -> DeletionResult: ...


def recover_deletions(transaction_root: Path) -> RecoveryReport: ...
```

Use failure-injection callbacks in tests. Do not shell out to `rm`.

Multiple filesystem pointer files cannot be replaced atomically as a group. The
transaction therefore journals progress before and after every rename/pointer write,
durably flushes the journal and affected parent directories at every boundary, holds
the global operation guard while in process, and runs recovery during application
startup before registry/model initialization or route availability. The hidden
replacement dataset and every prior pointer value are included in rollback metadata.
This guarantees that clients never observe a half-committed cascade even though the
underlying writes are sequential.

**Step 4: Run GREEN**

```bash
/home/team11/asl-glove/.venv/bin/pytest \
  tests/test_deletion_transactions.py \
  tests/test_launcher.py \
  tests/test_workflow_web.py \
  tests/test_package_assets.py -q
```

**Step 5: Commit**

```bash
git add src/asl_glove/deletion.py src/asl_glove/filesystem.py \
  src/asl_glove/launcher.py tests/test_deletion_transactions.py \
  tests/test_launcher.py tests/test_workflow_web.py tests/test_package_assets.py
git commit -m "feat: add recoverable permanent deletion transactions"
```

## Task 13: Support Individual Model Deletion

**Files:**

- Modify: `src/asl_glove/model_artifacts.py`
- Modify: `src/asl_glove/deletion.py`
- Modify: `src/asl_glove/workflows.py`
- Modify: `src/asl_glove/web.py`
- Modify: `tests/test_model_artifacts.py`
- Modify: `tests/test_deletion_transactions.py`
- Modify: `tests/test_workflows.py`
- Modify: `tests/test_workflow_web.py`

**Step 1: Write failing preview/delete tests**

Routes:

```text
GET    /api/models/{model_id}/deletion-preview
DELETE /api/models/{model_id}
```

Strict delete body:

```python
class DeleteModelRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    confirmation_model_id: str
    deletion_token: str
```

Require:

- preview contains ID, active state, estimated bytes, direct-child identity/hash, and
  dataset/metrics when safely readable;
- a safely resolved direct-child model remains individually deletable when its
  manifest, metrics, hash, or runtime compatibility is broken; preview labels unknown
  metadata explicitly and never unpickles;
- token is authenticated with a process-local random secret over model
  ID/hash/current-pointer state plus a five-minute expiry, and fails after state change
  or service restart;
- typed ID must match exactly;
- active model deletion is allowed and clears current pointer;
- inactive deletion does not change pointer;
- busy operation returns 409;
- missing returns 404;
- invalid confirmation returns 422;
- failure leaves either original valid artifact/pointer or completed deletion, never a
  partial visible artifact;
- successful active deletion yields `No active model` and prediction disabled.

**Step 2: Run RED**

```bash
/home/team11/asl-glove/.venv/bin/pytest \
  tests/test_model_artifacts.py \
  tests/test_deletion_transactions.py \
  tests/test_workflows.py \
  tests/test_workflow_web.py -q
```

**Step 3: Implement under the single operation guard**

Do not accept arbitrary filesystem paths from the API. Resolve the validated model ID
server-side to one non-symlink direct child and pass only safe `DeletionTarget` objects
to the transaction engine. Activation stays strict, but deletion requires only safe
identity/containment plus confirmation; corruption must not make an artifact immortal.

**Step 4: Run GREEN**

```bash
/home/team11/asl-glove/.venv/bin/pytest \
  tests/test_model_artifacts.py \
  tests/test_deletion_transactions.py \
  tests/test_workflows.py \
  tests/test_workflow_web.py -q
```

**Step 5: Commit**

```bash
git add src/asl_glove/model_artifacts.py src/asl_glove/deletion.py \
  src/asl_glove/workflows.py src/asl_glove/web.py \
  tests/test_model_artifacts.py tests/test_deletion_transactions.py \
  tests/test_workflows.py tests/test_workflow_web.py
git commit -m "feat: permanently delete saved models"
```

## Task 14: Support Dataset Cascade Deletion and Automatic Replacement

**Files:**

- Modify: `src/asl_glove/dataset_registry.py`
- Modify: `src/asl_glove/deletion.py`
- Modify: `src/asl_glove/model_artifacts.py`
- Modify: `src/asl_glove/workflows.py`
- Modify: `src/asl_glove/web.py`
- Modify: `tests/test_dataset_registry.py`
- Modify: `tests/test_deletion_transactions.py`
- Modify: `tests/test_model_artifacts.py`
- Modify: `tests/test_workflows.py`
- Modify: `tests/test_workflow_web.py`

**Step 1: Write failing cascade-plan tests**

Routes:

```text
GET    /api/datasets/{dataset_id}/deletion-preview
DELETE /api/datasets/{dataset_id}
```

Strict body:

```python
class DeleteDatasetRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    confirmation_display_name: str
    deletion_token: str
```

Preview includes:

- dataset ID/name;
- current revision and all historical revision IDs;
- the union of all recording IDs ever owned across historical revisions, with current
  and historical-only counts distinguished;
- every dependent v1/v2 model ID;
- active dataset/model flags;
- estimated bytes;
- replacement dataset preview when active.

Require:

- exact typed display name;
- fresh token is authenticated with a process-local random secret over
  metadata/revisions/recordings/model dependencies/active pointers plus a five-minute
  expiry, and fails after state change or service restart;
- cross-dataset/shared recording ownership blocks; repeated membership in revisions of
  this same dataset is valid;
- missing/tampered recording blocks rather than silently skipping;
- a model with trustworthy dependency provenance is included even if otherwise broken;
  an unassociated/ambiguous broken model blocks the cascade with instructions to delete
  that model individually first;
- inactive dataset deletion preserves active dataset;
- any dependent active model is cleared;
- deleting the active dataset while the active model belongs to another dataset
  preserves that active model and prediction state;
- active dataset deletion creates and activates one fresh empty live-glove dataset;
- current session is invalidated;
- all dependent models and owned recording dirs are removed;
- unrelated datasets/recordings/models remain byte-identical;
- WebSocket publishes new active IDs only after pointer commit;
- barrier tests prove training validation/snapshot/task publication cannot interleave
  with dataset deletion;
- injected failures at every transaction phase recover deterministically.

**Step 2: Run RED**

```bash
/home/team11/asl-glove/.venv/bin/pytest \
  tests/test_dataset_registry.py \
  tests/test_deletion_transactions.py \
  tests/test_model_artifacts.py \
  tests/test_workflows.py \
  tests/test_workflow_web.py -q
```

**Step 3: Implement dependency discovery and cascade**

Server-side deletion plan:

```python
@dataclass(frozen=True, slots=True)
class DatasetDeletionPlan:
    dataset: LoadedDataset
    owned_recording_ids: tuple[str, ...]
    dependent_model_ids: tuple[str, ...]
    clears_active_model: bool
    replacement_dataset: DatasetMetadata | None
    token: str
```

Prepare the replacement empty dataset under the hidden transaction directory before
staging the active dataset. Publish both the replacement dataset directory and its
active pointer only inside the transaction's pointer-commit phase; a pre-commit failure
must not leave an extra visible empty dataset.

Compute `owned_recording_ids` from the union of all historical revisions, not only the
current revision, so an administratively excluded old recording cannot be orphaned.

**Step 4: Run GREEN**

```bash
/home/team11/asl-glove/.venv/bin/pytest \
  tests/test_dataset_registry.py \
  tests/test_deletion_transactions.py \
  tests/test_model_artifacts.py \
  tests/test_workflows.py \
  tests/test_workflow_web.py -q
```

**Step 5: Commit**

```bash
git add src/asl_glove/dataset_registry.py src/asl_glove/deletion.py \
  src/asl_glove/model_artifacts.py src/asl_glove/workflows.py \
  src/asl_glove/web.py tests/test_dataset_registry.py \
  tests/test_deletion_transactions.py tests/test_model_artifacts.py \
  tests/test_workflows.py tests/test_workflow_web.py
git commit -m "feat: cascade delete datasets and dependent models"
```

## Task 15: Add Confirmed Deletion UI

**Files:**

- Modify: `src/asl_glove/static/train.html`
- Modify: `src/asl_glove/static/train.js`
- Modify: `src/asl_glove/static/predict.html`
- Modify: `src/asl_glove/static/predict.js`
- Modify: `src/asl_glove/static/styles.css`
- Modify: `tests/test_static_dashboard.py`

**Step 1: Write failing UI contract tests**

Require:

- individual model Delete actions;
- dataset Delete action;
- server preview fetch before confirmation;
- exact affected recordings/models/bytes in dialog;
- typed-name/ID input;
- destructive submit disabled until exact client match;
- server still independently validates confirmation/token;
- active model deletion yields visible no-model state;
- active dataset deletion shows new replacement dataset;
- stale-preview retry state;
- keyboard focus trap/return, Escape cancel, and accessible dialog labels;
- no bright filled status badges, gradients, circular badges, external assets, or
  client-only deletion.

**Step 2: Run RED**

```bash
/home/team11/asl-glove/.venv/bin/pytest tests/test_static_dashboard.py -q
```

**Step 3: Implement one reusable confirmation dialog**

Use one shared plain-JavaScript dialog/controller for model and dataset deletion. Do not
duplicate request/state logic between Train and Predict.

After success:

- refetch dataset/model catalogs;
- clear stale local selection;
- consume server compact state;
- never assume deletion succeeded solely from HTTP disconnect or client state.

**Step 4: Run GREEN**

```bash
/home/team11/asl-glove/.venv/bin/pytest \
  tests/test_static_dashboard.py \
  tests/test_workflow_web.py -q
```

**Step 5: Commit**

```bash
git add src/asl_glove/static tests/test_static_dashboard.py
git commit -m "feat: confirm model and dataset deletion in the dashboard"
```

## Task 16: Prepare, Review, and Merge the Release Candidate

**Files:**

- Modify: `README.md`
- Modify: `docs/TASKS.md`
- Modify: `docs/mac-dashboard-connection.md`
- Create: `docs/model-dataset-rollout-checklist.md`

**Step 1: Run the complete automated gate in the implementation worktree**

```bash
cd /home/team11/.config/superpowers/worktrees/asl-glove/model-dataset-management
export PATH="/home/team11/asl-glove/.venv/bin:$PATH"
export PYTHONPATH="$PWD/src"
python -c 'import pathlib, asl_glove; expected = pathlib.Path.cwd() / "src" / "asl_glove"; actual = pathlib.Path(asl_glove.__file__).resolve().parent; assert actual == expected.resolve(), (actual, expected)'
ruff check .
ruff format --check .
pytest -q
git diff --check
```

The gate includes:

- existing A/B/C capture timing remains 30 packets over three seconds;
- existing feature vectors are unchanged;
- recording-level holdout remains enforced;
- active dataset and active model are independent;
- session invalidation, single-critical-section publication, and process locking work;
- capture-intent interruption at every durability boundary recovers exact ownership;
- artifact-schema-v1 and v2 compatibility tests pass;
- v1 models map to exact reconstructed revisions without manifest rewrites;
- interruption after every deletion target rename and pointer write recovers;
- malformed recovery state prevents application startup;
- no endpoint accepts dataset uploads or arbitrary model bytes;
- service/helper tests cover loopback-only operation, idempotency, host-key failure,
  port collision, health timeout cleanup, and simulated-source rejection.

**Step 2: Complete operator and UI documentation**

Document:

- exact R4 service install/rollback/status commands;
- exact Mac host-key pin, alias setup, helper install/start/stop/status commands;
- dataset/model lifecycle and the difference between selecting and activating;
- permanent deletion consequences and recovery diagnostics;
- the explicit post-merge migration sequence in Task 17.

Verify the UI remains offline-first with no CDN, React, gradients, or circular
badge-heavy treatment; dialogs are keyboard accessible and usable at a narrow viewport;
and full catalogs stay out of the telemetry WebSocket.

**Step 3: Commit and inspect the release candidate**

```bash
git add README.md docs src scripts deploy tests .env.example
git status --short
git diff --cached --check
git diff --cached --stat
git commit -m "feat: manage live datasets and saved models"
```

Inspect the complete branch diff against `origin/main`. The branch must contain no raw
recordings, model bytes, `.env`, firmware pin secrets, runtime registries, transaction
journals, or generated migration reports.

**Step 4: Push and open the implementation PR**

```bash
git push -u origin feature/model-dataset-management
gh pr create \
  --base main \
  --head feature/model-dataset-management \
  --title "Manage live datasets and saved models" \
  --body-file docs/model-dataset-rollout-checklist.md
```

Wait for required checks and review. Address findings on the feature branch and rerun
Step 1 after every behavior change.

**Step 5: Stop at the deployment gate**

Do not run migration scripts against `/home/team11/asl-glove-runtime`, install the
service, or replace the Mac helper from the feature worktree. Deployment requires:

1. all automated checks passing;
2. explicit user approval to merge;
3. the PR merged into `main`;
4. the exact merged commit known.

## Deployment Gate: Update the Canonical R4 Checkout

After merge approval and merge, verify the canonical checkout is clean and fast-forward
it to the exact merged commit:

```bash
cd /home/team11/asl-glove
test -z "$(git status --porcelain)"
git fetch origin
git switch main
git pull --ff-only origin main
test "$(git rev-parse HEAD)" = "$(git rev-parse origin/main)"
```

If the checkout is dirty, the branch cannot switch, or `main` cannot fast-forward, stop
without stashing/resetting user work. Do not continue Task 17 until the merged code is
the code at `/home/team11/asl-glove`.

## Task 17: Deploy, Migrate, and Verify the Real R4 Runtime

**Files:**

- Runtime only: `/home/team11/asl-glove-runtime/recordings/**`
- Runtime only: `/home/team11/asl-glove-runtime/datasets/**`
- Runtime only: `/home/team11/asl-glove-runtime/models/**`
- Runtime evidence only:
  `/home/team11/asl-glove-runtime/reports/model-dataset-rollout-<timestamp>.json`

The report is outside Git and contains hashes/counts/status only, never raw sensor rows.

**Step 1: Freeze mutation and capture the live baseline**

Stop the user service if it already exists, stop any manually launched dashboard through
its owning terminal or exact verified PID, and prove no dashboard process is still
writing:

```bash
systemctl --user stop asl-glove-dashboard.service 2>/dev/null || true
ss -ltnp | grep ':8000' || true
```

Do not use a broad `pkill`. Capture the migration-time truth:

- every pre-existing recording ID and file hash;
- every pre-existing model ID, manifest hash, and model-byte hash;
- active-model pointer bytes and target;
- discovered label counts and session IDs;
- filesystem/device IDs and disk usage.

The planning snapshot was 39 recordings and four models. The live baseline may be
larger; all discovered valid pre-existing artifacts must be preserved.

**Step 2: Create and verify an out-of-runtime backup**

Before any live `--apply`, verify free space and make a byte-preserving backup at:

```text
/home/team11/asl-glove-backups/model-dataset-<timestamp>/
```

The backup must be outside Git and outside every configured production runtime root.
Copy the freeze-point recordings, models, pointer, and any existing datasets with
metadata/permissions preserved. Generate source and backup SHA-256 inventories and
require exact equality before continuing. Record the backup path and inventory hash in
the rollout report.

Keep this backup until migration, service restart, model activation, and prediction are
accepted. Do not advertise production deletion as available until the backup and
rehearsal checks have passed.

**Step 3: Rehearse migration and deletion against a clone**

Create a second copy from the verified backup under:

```text
/home/team11/asl-glove-verification/model-dataset-<timestamp>/
```

Point every recording/dataset/model/transaction/lock setting at this verification tree.
Run migration dry-run and apply there first. Start a clearly marked verification-only
application on `127.0.0.1:18000` (or use its ASGI test harness) with an explicitly
configured test sensor source; it must never fall back to simulation implicitly.

Verify against the clone:

- all historical revisions/models map exactly;
- deleting its active model yields `No active model`;
- deleting its active dataset removes only that clone's owned recordings/models;
- a fresh empty dataset is activated;
- interruption at capture and deletion durability boundaries recovers before requests;
- the production roots and production lock file remain untouched.

Stop the verification instance before continuing. Retain its evidence until final
acceptance; never create fixture artifacts inside the production model directory.

**Step 4: Dry-run and apply the migration from merged `main`**

```bash
cd /home/team11/asl-glove
.venv/bin/python scripts/migrate_dataset_registry.py \
  --data-root /home/team11/asl-glove-runtime/recordings \
  --dataset-root /home/team11/asl-glove-runtime/datasets \
  --model-root /home/team11/asl-glove-runtime/models \
  --dry-run
```

Compare the dry-run report with the just-captured baseline. It must report all
pre-existing artifacts, exact label/session counts, the same active model, valid
subset fingerprints, and no mutation. Resolve any discrepancy before `--apply`.

```bash
.venv/bin/python scripts/migrate_dataset_registry.py \
  --data-root /home/team11/asl-glove-runtime/recordings \
  --dataset-root /home/team11/asl-glove-runtime/datasets \
  --model-root /home/team11/asl-glove-runtime/models \
  --apply
```

Run `--dry-run` again and recompute baseline hashes. Recording bytes, model directories,
and the pre-existing active-model pointer must remain byte-for-byte identical.

**Step 5: Install and verify the R4 service**

```bash
cd /home/team11/asl-glove
loginctl show-user team11 -p Linger
id -nG team11
bash -n scripts/install_dashboard_service.sh
scripts/install_dashboard_service.sh --dry-run
scripts/install_dashboard_service.sh
systemctl --user is-enabled asl-glove-dashboard.service
systemctl --user is-active asl-glove-dashboard.service
systemctl --user status asl-glove-dashboard.service --no-pager
journalctl --user -u asl-glove-dashboard.service -n 100 --no-pager
ss -ltnp | grep '127.0.0.1:8000'
curl --fail --max-time 5 http://127.0.0.1:8000/api/status
```

Require `Linger=yes` and membership in `dialout` before relying on boot startup/serial
access.

Reject any listener on `0.0.0.0:8000` or `[::]:8000`. Restart the user manager or reboot
the R4 once and prove the service returns without an interactive SSH login.

**Step 6: Pin SSH and install the merged Mac helper**

On the Mac, follow `docs/mac-dashboard-connection.md` to compare the discovered
`team11.local` ED25519 key exactly with
`SHA256:VyLZT5k9etfoUrKN6nVDaPYzildRhZhg7ln9aSEgPr8`, pin it, and install the strict
`asl-r4` SSH block. Then install only the merged helper:

```bash
mkdir -p "$HOME/.local/bin"
scp asl-r4:/home/team11/asl-glove/scripts/asl-glove-site \
  "$HOME/.local/bin/asl-glove-site"
chmod 0755 "$HOME/.local/bin/asl-glove-site"
"$HOME/.local/bin/asl-glove-site" start
"$HOME/.local/bin/asl-glove-site" status
"$HOME/.local/bin/asl-glove-site" stop
"$HOME/.local/bin/asl-glove-site" start
```

Prove repeated `start` reuses the control master, `stop` closes only the tunnel, and the
helper contains no numeric R4 address.

**Step 7: Smoke the non-destructive production lifecycle**

With the ESP32 attached, verify:

- `/api/status` reports the real serial source, never silent simulation;
- `legacy-abc` contains every baseline recording;
- every baseline model is listed without unpickling;
- the original active model remains active;
- each compatible historical model activates against its exact referenced subset;
- after historical activation checks, the freeze-point active model is reactivated,
  its pointer hash is verified, and a three-second button prediction displays that
  exact restored model ID;
- creating/selecting a temporary empty dataset invalidates the old session;
- switching back to `legacy-abc` works;
- no pre-existing raw/model bytes changed.

Do not run a permanent-delete smoke test against the production roots.

**Step 8: Record runtime evidence, accept, and clean temporary copies**

Write the external runtime report with the merged commit, dynamic before/after counts,
aggregate hashes, service status, serial-source status, model activation results,
isolated deletion-smoke result, and any deviations. Do not commit this report on
`main`; if a repository checkpoint is later desired, create a separate documentation
branch and PR containing only sanitized evidence.

After explicit acceptance, remove the verification clone. Remove the temporary backup
only after the user confirms the migrated runtime and predictions are good; otherwise
keep it as the rollback source. Cleanup must target the exact recorded absolute paths,
never a wildcard.

Final checks:

```bash
cd /home/team11/asl-glove
.venv/bin/ruff check .
.venv/bin/ruff format --check .
.venv/bin/pytest -q
git status --short --branch
git check-ignore -v .env firmware/flex_reader/config.h data/raw models
```

The canonical checkout must remain clean, runtime roots must remain outside Git, and the
production service/tunnel must be healthy.

## 3. Final Definition of Done

- [ ] R4 dashboard runs as a user service and remains loopback-only.
- [ ] Mac helper uses `team11.local`, not a changing numeric IP.
- [ ] Helper starts/reuses the tunnel and verifies real, non-simulated status.
- [ ] Every recording present at the migration freeze point is byte-identical after
      registration under `legacy-abc`.
- [ ] Every model artifact and the active pointer present at the migration freeze point
      are byte-identical after migration.
- [ ] Every legacy model maps to an exact reconstructed historical revision; the
      verified planning snapshot yields 18/24/27/39-recording revisions.
- [ ] Users can create/select a live-glove A/B/C dataset.
- [ ] Collection sessions cannot cross datasets.
- [ ] Every capture is protected by a durable recoverable intent and appends one
      immutable dataset revision.
- [ ] Every new model binds to one exact dataset/revision/data fingerprint/revision hash.
- [ ] Historical models remain compatible when unrelated recordings are added.
- [ ] Missing/mutated referenced data still blocks model activation.
- [ ] Saved models are listed without unpickling.
- [ ] Model activation is explicit, validated, atomic, and operation-guarded.
- [ ] Prediction displays the exact model used.
- [ ] Deleting the active model is allowed and yields `No active model`.
- [ ] A safely resolved broken model can be deleted individually without unpickling.
- [ ] Dataset deletion preview lists every recording and dependent model.
- [ ] Dataset deletion requires a fresh token and exact typed name.
- [ ] Dataset cascade permanently removes only its owned recordings and dependent
      models.
- [ ] Deleting the active dataset automatically creates/activates a fresh empty dataset.
- [ ] Deleting a dataset preserves an active model belonging to another dataset.
- [ ] Crash recovery prevents partial visible deletion.
- [ ] Recovery completes before registry/model initialization and route availability.
- [ ] Dashboard and migration CLI share one cross-process runtime lock.
- [ ] A verified out-of-runtime backup and cloned-runtime rehearsal precede live apply.
- [ ] Implementation PR is approved/merged before canonical runtime migration.
- [ ] Complete tests/lint and real R4 smoke checks pass.
- [ ] No dataset importer, external model loader, IMU behavior, or new label scope was
      added.
