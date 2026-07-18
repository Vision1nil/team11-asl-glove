# Model and dataset management rollout

## Automated gate

- [ ] `ruff check .`
- [ ] `ruff format --check .`
- [ ] `pytest -q`
- [ ] `git diff --check`
- [ ] No recordings, model bytes, `.env`, reports, or runtime registries are tracked.

## Live R4 safety

- [ ] Stop the dashboard service and confirm port 8000 has no writer.
- [ ] Inventory recording IDs, model IDs, hashes, and active model pointer.
- [ ] Copy `/home/team11/asl-glove-runtime` to a timestamped directory under
      `/home/team11/asl-glove-backups`.
- [ ] Compare source and backup SHA-256 inventories.
- [ ] Run legacy migration with `--dry-run`.
- [ ] Confirm discovered counts and models match the frozen inventory.
- [ ] Run the migration with `--apply`.
- [ ] Run it again and confirm `changed` is `false`.

## Acceptance

- [ ] Install/restart `asl-glove-dashboard.service` from merged `main`.
- [ ] `/api/health` reports `status: ok`.
- [ ] `/api/datasets` shows `legacy-abc` active with every frozen recording.
- [ ] `/api/models` shows every frozen model and the original active model.
- [ ] Train and Predict pages load through the Mac tunnel.
- [ ] Switching datasets invalidates the old session.
- [ ] Switching models changes the exact model ID shown by prediction.
- [ ] Preserve the backup until the team accepts real A/B/C prediction.
