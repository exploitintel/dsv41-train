# Rules for agents in dsv41-train

Read `README.md`, `docs/dataset-guide.md`, `docs/operations.md`, and `docs/architecture-spec.md` before changing code.

## Cluster safety

1. Operate only on the nodes explicitly configured in your local `cluster.env` / `nodes.json`
   (both gitignored). Never commit real cluster IPs, host inventories, or SSH credentials.
2. Never run a GPU training or test workload beside a live serving stack. Stop every active GPU
   container or bare-metal GPU process across all participating ranks before launching training,
   and restore serving only when explicitly authorized.
3. Never materialize full BF16 copies of routed MXFP4 experts (~1,087 GB) or unsharded 256K
   activations. Every new op or memory-plan change must be bounded and verified against the
   `--memory=112g --memory-swap=112g` container cap and swap thresholds (`cgroup_swap_bytes == 0`,
   `pswpout_delta <= 256`, `pswpin_delta <= 1024`).
4. Never `rsync --delete` or overwrite live code in the head node's `~/dsv41-train/` while
   `dsv41-train` containers are running (that directory is bind-mounted read-only into Rank 0 at
   `/opt/dsv41-train:ro`). Updating the host-only `dsv41_train/monitor.py` via targeted `scp` is
   safe because training containers do not import `monitor.py`.
5. Never commit datasets, raw traces, model weights, adapters, bundles, checkpoints, or API keys
   (`.env`, W&B tokens).

## Verification and style

6. Verify changes against the qualification gates (`gate0` through `gate3`) and `pytest -v`. Never
   claim a kernel, step, or UI change works without measured numbers or live verification.
7. Plain hyphens only in all files, commits, and replies. No em dashes or en dashes.
8. Keep changes small and auditable. Run `pytest -v` and independent self-review before committing.
   Work on a topic branch; commit as `Exploit Intel <dev@exploit-intel.com>`.
