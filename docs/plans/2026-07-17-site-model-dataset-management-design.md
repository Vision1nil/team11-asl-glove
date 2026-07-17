# Site Startup and Model/Dataset Management Design

**Date:** 2026-07-17

**Status:** Validated design; implementation not started

**Runtime authority:** R4 at `/home/team11/asl-glove`

## 1. Summary

The next product increment has two related operator goals:

1. make the existing dashboard reliably start and reconnect from the Mac even when the
   R4's numeric IP address changes; and
2. replace the single global training pool/current-model view with explicit live-glove
   datasets and a saved-model library.

The dashboard remains private to the R4 loopback interface. A user-level R4 service owns
the server process, while a Mac-side helper owns the SSH tunnel. `team11.local` replaces
the changing numeric IP in the operator workflow.

Training data remains live-glove-only. The user can create and select named datasets,
collect A/B/C recordings into the active dataset, train multiple immutable models, and
explicitly choose the active prediction model. The user can permanently delete a model.
The user can also permanently delete a dataset and, after a typed confirmation, cascade
the deletion to its recordings and dependent models. Deleting
the active dataset automatically creates and selects a fresh empty dataset. If the active
model is deleted directly or through a cascade, prediction enters a clear `No active
model` state.

Dataset upload/import, `outputs.zip`, external pretrained models, rate conversion, and
external CSV mapping are not part of this increment.

## 2. Confirmed Decisions

- All implementation and Git source-of-truth work occurs on the R4.
- Keep the dashboard bound to `127.0.0.1`; do not expose it on `0.0.0.0`.
- The R4 server and the Mac tunnel are separate responsibilities.
- Use the stable mDNS hostname `team11.local`; it has already resolved successfully.
- Dataset creation uses only recordings captured from the connected glove.
- A dataset has a fixed display name and A/B/C label contract for this increment.
- Creating a dataset selects it and invalidates any old collection session.
- Training creates a new immutable model artifact and activates it.
- Historical models remain listed and can be explicitly activated.
- Changing a model selection control alone never activates it; activation is a separate
  confirmed action.
- Deleting the active model is allowed and leaves prediction disabled.
- Deleting a dataset permanently deletes its recordings and all models trained from it.
- Deleting the active dataset automatically creates and activates a new empty dataset.
- Dataset deletion requires a fresh server-generated preview token and typing the exact
  dataset display name.
- There is no user-visible trash or undo in this increment.
- Raw recording files are never edited. Explicit confirmed dataset deletion is the only
  path that can remove them.
- Imported datasets and model uploads are explicit non-goals.

## 3. Current R4 State That Must Survive Migration

The verified planning snapshot contains:

- 39 immutable recordings;
- label counts A=12, B=14, C=13;
- two collection sessions;
- four immutable Random Forest model artifacts;
- one `current.json` active-model pointer;
- one global recording directory and no dataset registry.

The four saved models already retain their manifests and model bytes. Only the current
model is exposed by the API/UI.

The existing model loader compares a model manifest with the entire current recording
catalog. Consequently, adding recordings makes an older model appear stale even when
every recording used by that older model is unchanged. Model switching therefore
requires subset-based provenance validation before a selector can be safely enabled.

The four v1 model subsets are strictly nested:

```text
model-20260717T063857-3346c609db44 -> 18 recordings (6/6/6)
model-20260717T064118-654eeeb8bd29 -> 24 recordings (8/9/7)
model-20260717T064222-50c3e254dac7 -> 27 recordings (9/9/9)
model-20260717T151140-1bd61f4bb46b -> 39 recordings (12/14/13, active)
```

Migration must use counts captured after all dashboard writers stop rather than assume
the planning snapshot stayed fixed. It must:

1. create one `legacy-abc` dataset;
2. reconstruct an exact historical revision for every distinct v1 model recording set
   and a final full-set revision when needed;
3. associate each artifact-schema-v1 model with its exact revision by recording IDs and
   the existing data fingerprint without rewriting its immutable manifest;
4. preserve the current active model;
5. prove every freeze-point recording/model hash and existing prediction remains
   unchanged.

## 4. Terminology

### Recording

One immutable three-second, 30-packet A/B/C example stored in its existing recording
directory. A recording has exactly one owning dataset.

### Dataset

A named collection of recording IDs used for collection and training. A dataset is not a
copy of recording bytes.

### Dataset revision

An immutable membership snapshot created whenever a recording is appended or an
administrative exclusion is made. Training always binds to an exact revision.

### Collection session

The current glove-wearing/collection period. A session belongs to one dataset. Changing
the active dataset invalidates the current session.

### Model artifact

An immutable directory containing a model, manifest, metrics, hashes, feature contract,
and exact dataset provenance.

### Active dataset

The dataset that receives new glove recordings and is used by the Train page.

### Active model

The model used by button-driven prediction. The active model may have been trained from
a dataset other than the active collection dataset.

## 5. Startup Architecture

### 5.1 R4 service

Install a user-level systemd unit:

```text
~/.config/systemd/user/asl-glove-dashboard.service
```

The checked template lives at:

```text
deploy/systemd/asl-glove-dashboard.service
```

It runs:

```text
/home/team11/asl-glove/.venv/bin/python
/home/team11/asl-glove/scripts/run_dashboard.py
```

with:

- `WorkingDirectory=/home/team11/asl-glove`;
- `Restart=on-failure`;
- a short bounded restart delay;
- logs available through `journalctl --user`;
- enablement under `default.target`.

User lingering is already enabled on the R4, so this can start at boot and survive SSH
logout without sudo.

### 5.2 Mac helper

The source-controlled helper is authored on the R4 and installed onto the Mac at:

```text
~/.local/bin/asl-glove-site
```

It uses a pinned SSH alias for `team11.local` and supports:

```text
asl-glove-site start
asl-glove-site stop
asl-glove-site status
```

`start`:

1. starts the R4 user service idempotently;
2. creates or reuses a controlled SSH tunnel socket;
3. forwards Mac `127.0.0.1:8000` to R4 `127.0.0.1:8000`;
4. waits for `/api/status`;
5. verifies the source is not silently simulated;
6. opens the requested dashboard route.

`stop` closes the Mac tunnel. It does not stop the R4 service.

The helper never disables SSH host checking. One-time Mac setup compares the discovered
ED25519 key with the independently verified R4 fingerprint
`SHA256:VyLZT5k9etfoUrKN6nVDaPYzildRhZhg7ln9aSEgPr8`, pins only an exact match, and
configures `StrictHostKeyChecking=yes`, key-only batch authentication, and a bounded
connect timeout.

The helper checks its SSH control master before reuse, distinguishes a stale socket from
an unrelated process occupying port 8000, retries health for a bounded period, parses
`source.simulated` as JSON, and closes only a tunnel it created when startup fails.

## 6. Runtime Layout

Keep existing absolute runtime roots and add a dataset registry:

```text
/home/team11/asl-glove-runtime/
├── recordings/
│   └── <recording_id>/
├── datasets/
│   ├── active.json
│   ├── legacy-abc/
│   │   ├── metadata.json
│   │   ├── current.json
│   │   └── revisions/
│   │       └── <revision_id>.json
│   └── <dataset_id>/
├── models/
│   ├── current.json
│   └── <model_id>/
├── .capture-intents/
├── .deletion-transactions/
└── .asl-glove.lock
```

### 6.1 Dataset metadata

`metadata.json` is immutable:

```json
{
  "dataset_schema_version": 1,
  "dataset_id": "dataset-20260717-ab12cd34",
  "display_name": "July glove test",
  "created_at": "2026-07-17T20:00:00+00:00",
  "source": "live_glove",
  "labels": ["A", "B", "C"]
}
```

Names are trimmed, bounded text. IDs remain server-generated safe identifiers.

### 6.2 Dataset revision

Every revision is immutable and content-addressed:

```json
{
  "dataset_revision_schema_version": 1,
  "dataset_id": "dataset-20260717-ab12cd34",
  "revision_id": "revision-000004-<hash-prefix>",
  "parent_revision_id": "revision-000003-<hash-prefix>",
  "created_at": "2026-07-17T20:04:00+00:00",
  "recording_ids": ["recording-...", "recording-..."],
  "counts": {"A": 1, "B": 1, "C": 2},
  "data_fingerprint": "<existing-scoped-data-sha256>",
  "revision_sha256": "<canonical-revision-sha256>"
}
```

`data_fingerprint` preserves the existing v1 dataset fingerprint algorithm over exactly
the referenced recording contents. `revision_sha256` separately binds the canonical
membership/metadata and is used by `revision_id` and pointer integrity. The dataset's
`current.json` atomically points at one validated revision and its `revision_sha256`.
Appending a capture writes a new revision and replaces only that pointer.

### 6.3 Ownership invariant

One recording ID can appear in any number of historical revisions of the same dataset,
but never under two dataset IDs. Ownership is the union across all of a dataset's
revisions, so a recording excluded from the current revision remains owned and is
included in cascade deletion. A cross-dataset violation blocks training and deletion.

### 6.4 Capture durability and process ownership

Before publishing a new raw recording, the R4 fsyncs a capture-intent record containing
the allocated recording ID, dataset ID, parent revision, label, and session. It then
publishes the validated recording directory, publishes the new dataset revision, and
completes the intent. Startup recovery can therefore finish the exact intended
registration after a power loss instead of guessing from whichever dataset is active.
Failure before recording-directory publication removes only private temporary state and
does not change membership. After publication, the raw recording is immutable: the R4
must complete its journaled registration or remain unavailable until recovery does.

Every revision is validated by rescanning its complete recording-ID set from the
configured recording root; a fingerprint is never incrementally guessed from only the
new capture.

The dashboard holds `.asl-glove.lock` for its process lifetime. Migration and other
mutating maintenance commands take the same exclusive OS-backed lock, preventing a
manual second server or CLI from racing the dashboard.

## 7. Model Library

### 7.1 Catalog

The model catalog is derived from safe inspection of direct model directories. Listing
metadata never unpickles a model. Each entry reports:

- model ID;
- derived display label;
- creation time;
- active state;
- compatibility/activation state and reason;
- dataset ID, revision ID, data fingerprint, revision hash, and counts;
- labels and exact feature specification;
- accuracy and macro F1;
- runtime versions.

Unexpected files, symlinks, incomplete temporary directories, tampered hashes, and
incompatible artifacts are surfaced as non-activatable catalog entries rather than
crashing the list.

### 7.2 Legacy model compatibility

Artifact-schema-v1 models have no `dataset_id`. They are mapped read-only to the exact
synthesized `legacy-abc` revision whose recording IDs and existing data fingerprint
match. Their original manifests are not rewritten.

An older model is compatible when:

1. every recording ID referenced by its manifest still exists exactly once;
2. a catalog constructed from that referenced subset produces the stored fingerprint,
   counts, and deterministic split;
3. calibration, runtime, labels, estimator type, classes, feature names/count, manifest
   hash, and model-byte hash still match.

New recordings added to the dataset do not stale the older model. Mutation or deletion
of one of its referenced recordings does.

### 7.3 Activation

Activation validates all metadata and bytes before one safe in-memory model load. Only
then does it atomically replace `models/current.json`.

The selected model ID in a dropdown is client-local state. Prediction changes only after
an explicit successful activation response.

### 7.4 Training

Training snapshots the active dataset's current revision at operation start. It uses the
existing recording-level A/B/C split, publishes a new immutable artifact-schema-v2
model, and activates it only if the operation still owns the activation gate.

Dataset switching or deletion cannot overlap training.

Validation, context snapshot, busy-state publication, and task publication form one
async critical section. Catalog REST reads use committed cached snapshots or the same
guard, so background filesystem work never leaks staged state.

## 8. Deletion Semantics

### 8.1 Individual model deletion

Deleting a model:

1. obtains the global workflow/administrative operation lock;
2. validates a fresh deletion preview token and exact typed model ID;
3. prepares removal of `current.json` if that model is active;
4. moves the artifact into the internal deletion transaction area;
5. commits the pointer removal and transaction journal as the transaction's visible
   boundary;
6. permanently removes the staged artifact;
7. refreshes model and prediction state.

Deleting the active model is allowed. Prediction becomes `No active model`.

A safely resolved direct-child model remains individually deletable even if its
manifest, metrics, hash, or runtime compatibility is broken. Its preview shows unknown
metadata and safe identity/size information without unpickling. This prevents corrupted
artifacts from becoming undeletable.

### 8.2 Dataset cascade deletion

The preview lists:

- dataset name/ID;
- the union of current and historical recording IDs/counts;
- all dependent model IDs;
- whether the dataset/model is active;
- estimated storage to remove;
- the automatically generated replacement dataset when applicable.

The confirmation request includes the exact typed dataset name and a five-minute token
authenticated with a process-local random secret over the canonical preview state and
expiry. The secret never leaves the R4. A service restart invalidates outstanding
previews. If membership or dependencies changed, the token is stale and the server
requires a new preview. This is a stale-state guard, not a substitute for user
authentication.

Deletion then:

1. acquires the single operation lock;
2. revalidates ownership, hashes, dependencies, typed name, and token;
3. if deleting the active dataset, prepares a fresh empty dataset inside the hidden
   transaction staging area and prepares the new active pointer;
4. clears the active model if it is dependent;
5. journals and stages the dataset registry directory, all owned recording directories,
   and all dependent model directories on the same filesystem;
6. sequentially publishes the replacement dataset and active pointers inside one
   guarded, journaled visible-commit phase;
7. marks the transaction committed;
8. permanently purges staged paths;
9. publishes compact dashboard state.

Every journal update, rename, pointer replacement, unlink, and purge is fsynced with its
affected parent directories. Multiple pointer files cannot be atomically replaced as a
group, so the journal stores prior values and progress at each write. A crash-safe
recovery pass completes or rolls back before any registry scan or route availability.
There is no externally observable partial cascade.

Only a dependent active model is cleared. If the active model belongs to another
dataset, deleting the active collection dataset preserves that model. An ambiguous
broken model that cannot be safely associated blocks cascade deletion until it is
deleted individually.

## 9. API Shape

### Dataset routes

```text
GET    /api/datasets
POST   /api/datasets
PUT    /api/datasets/active
GET    /api/datasets/{dataset_id}/deletion-preview
DELETE /api/datasets/{dataset_id}
```

### Model routes

```text
GET    /api/models
PUT    /api/models/active
GET    /api/models/{model_id}/deletion-preview
DELETE /api/models/{model_id}
```

Existing routes remain backward compatible:

```text
GET  /api/dataset
GET  /api/model
POST /api/model/train
POST /api/sessions
POST /api/captures/training
POST /api/captures/prediction
```

Strict request bodies reject extra fields. Expected status mapping:

- `201`: dataset created;
- `200`: activation/deletion complete;
- `404`: unknown dataset/model;
- `409`: workflow busy, stale preview, incompatible activation, or ownership conflict;
- `422`: invalid ID/name/confirmation.

## 10. Dashboard Experience

### 10.1 Train page

Add a Dataset workspace section:

- active dataset selector;
- dataset name, revision, A/B/C counts, and total;
- `New dataset`;
- `Use dataset`;
- `Delete dataset`;
- explicit message that switching datasets requires a new collection session.

Add a Saved models section:

- creation time;
- dataset;
- A/B/C counts;
- accuracy;
- macro F1;
- active state;
- compatibility reason;
- `Use model`;
- `Delete model`.

Training still occurs through the existing explicit button and automatically activates
the newly trained model.

### 10.2 Predict page

Add a compact saved-model selector and explicit `Activate model` button. Display the
exact model ID used for each result. When no model is active, prediction is disabled with
an actionable message.

### 10.3 Delete confirmation

Use a restrained modal/dialog with:

- exact objects/counts being deleted;
- cascade warning;
- typed-name field;
- disabled destructive button until the name matches;
- server error/state-change handling.

Do not use bright destructive fills, circular badges, gradients, external assets, or
client-only authorization logic.

## 11. State and Concurrency

- Keep catalog payloads out of the 50 Hz WebSocket state.
- WebSocket state contains only compact active dataset/model IDs, counts, current
  workflow, and operation results.
- Fetch full datasets/models catalogs through REST on page load and after a relevant
  state revision changes.
- Capture, training, prediction, dataset switching, model activation, and all deletion
  operations share one server-side operation guard.
- Validation, context snapshot, and operation-task publication happen in one guard
  acquisition; an ownership token remains valid until commit/rollback.
- An active three-second prediction cannot change model halfway through.
- An active capture cannot switch dataset halfway through.
- A stale asynchronous task cannot overwrite newer active pointers.
- A process-lifetime OS lock prevents a migration CLI or second dashboard process from
  touching the same runtime.

## 12. Failure Handling

- Missing/invalid registry files produce explicit blocked state; never reconstruct by
  guessing.
- A model list can include broken entries, but broken models cannot activate.
- Pointer replacement is atomic and includes the target manifest/revision hash.
- Deletion previews expire when dependency state changes.
- Filesystem symlinks, traversal, non-regular files, duplicate IDs, and paths outside
  configured roots are rejected.
- Service/tunnel helpers fail clearly on port conflicts, untrusted host keys, failed R4
  service health, or simulated source mode.
- No failure silently starts demo sensor data.
- Startup order is process lock, deletion recovery, capture-intent recovery, registry
  initialization, then route availability. Any malformed journal blocks startup.

## 13. Rollout

### Checkpoint A: stable startup

The implementation PR first proves the unit/helper with automated tests. After merge,
the canonical R4 service starts at boot, the Mac helper uses `team11.local`, tunnel
health is verified, and the server remains loopback-only.

### Checkpoint B: registry and legacy migration

All artifacts present at the migration freeze point appear under `legacy-abc`; each
legacy model maps to its exact reconstructed revision, the active model is unchanged,
and all prior predictions/tests still pass.

### Checkpoint C: normal lifecycle

New/select dataset, live capture, train, list, activate, and predict all work without
deletion enabled.

### Checkpoint D: destructive lifecycle

Individual model deletion and confirmed dataset cascade deletion pass failure-injection
tests and an isolated cloned-runtime R4 smoke check.

The release candidate is tested and merged before the canonical checkout or runtime is
touched. With all dashboard writers stopped, rollout inventories and hashes the live
runtime, creates and verifies an out-of-runtime backup, rehearses migration/deletion
against a clone, applies migration from merged `main`, and installs the user service.
Production smoke checks are non-destructive. The temporary backup is removed only after
explicit acceptance.

## 14. Non-Goals

- dataset/file upload;
- `outputs.zip` integration;
- CSV column mapping;
- sampling-rate conversion;
- external or arbitrary `.joblib` model loading;
- cloud synchronization;
- user accounts or permissions;
- model renaming;
- dataset renaming;
- user-visible trash/undo;
- automatic retraining;
- automatic model selection;
- IMU implementation;
- new labels beyond A/B/C;
- React or external frontend dependencies.
