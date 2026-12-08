---
name: hpclab-cluster-onboarding
description: Set up HPC Lab for a user on a Slurm cluster (or the local simulator) — register the cluster from a site profile plus a private overlay, open the MFA-safe SSH connection, run cluster_inspect, fix storage/environment findings, and prove the setup with a smoke job. Use for first-time setup, a new student joining a lab, "hpclab doesn't connect", or moving to a new cluster.
---

# Onboarding a cluster

Setup steps are CLI commands the **user** runs in their terminal (registration writes a private file;
authentication needs their MFA). From the agent side you check the result with `cluster_inspect`.

## 0. Try it without a cluster first (2 minutes)

```bash
hpclab init --sim          # registers a local Slurm simulator as cluster "sim"
hpclab demo                # prepare → smoke → sweep → failure → recover → table, all local
```

## 1. Register the cluster

* A **site profile** holds a site's public rules: partitions, storage roles, poll limits, known issues
  with expiry. `hpclab cluster profiles` lists the bundled ones (`generic-slurm`, `hai`, `sim`): the
  template for any Slurm site, one university cluster, and the simulator.
* A **private overlay** holds the user's SSH alias, username, Slurm account, QoS and remote root. It
  never goes into a shared repo.

A site without a profile of its own starts from a copy of the template, filled in with what the site
documents (the file's header lists the `scontrol`, `sinfo` and `sacctmgr` commands to ask):

```bash
cp <generic-slurm.yaml> ~/.hpclab/profiles/mycluster.yaml   # its path: hpclab --json cluster profiles
# in the copy: cluster_id: mycluster (= the file name), login_host, partitions, gpu_types, storage paths
hpclab cluster add mycluster --ssh-host <host> --user <you> --account <account> \
  --remote-root /scratch/<you>/hpclab
```

`cluster add` takes the profile named like the cluster id and refuses an id the profile does not
declare, so `--profile generic-slurm` cannot register `mycluster`. For a site that has a bundled
profile, skip the copy and use that profile's id in place of `mycluster`.

Put outputs, venvs, caches and checkpoints on scratch, never on a small home quota.

## 2. Authenticate once per session (MFA/Duo sites)

`hpclab auth mycluster` opens an SSH master connection *in the user's terminal* (password and MFA
prompts go to them); the controller reuses it and never prompts on its own. When a tool returns
`auth_required`, ask the user to run exactly the `remediation` command it contains — don't retry in
a loop.

## 3. Inspect and fix

`cluster_inspect(cluster_id="mycluster")` → one line per check with status and findings:

| check | typical finding | fix |
|---|---|---|
| auth / identity | remote user ≠ overlay user | fix the overlay |
| scheduler | `sacct` unavailable | results still work; accounting-based budget settlement becomes `unknown` |
| storage | remote root under home / quota nearly full | move to scratch |
| limits | per-user GPU caps, QoS | informs `max_parallel` |
| capacity | free GPUs per partition/type | informs partition choice |
| nodes | drained nodes, locally observed bad nodes (with expiry) | nothing to do; recovery uses them |

`cluster_inspect(cluster_id="mycluster", checks=["capacity"], candidate_shapes=[{"partition": "gpu", "gpu_type": "a100", "gpus": 1, "time": "04:00:00"}])`
adds low-confidence start estimates for up to three placements.

Environment pitfalls worth checking before the first real job (the prepare step checks these
statically when `runtime.venv` is set): torch CUDA build vs driver (a wheel built for a newer CUDA
than the node driver supports sees no GPU; the profile fact `driver_cuda` records what the driver
supports), GPU architecture (a B200 needs `cu128` wheels or newer), editable installs that bypass the
code snapshot, HF/uv/torch caches on home.

## 4. Prove it with a smoke job

`hpclab onboard <cluster>` (CLI) inspects the cluster and runs a tiny 1-GPU smoke job end to end. Or
prepare the user's experiment with a `smoke` block and dispatch it: the smoke run goes first, and a
passing smoke = the environment, paths and outputs work on a compute node. Keep compute off the login
node entirely — HPC Lab never runs training, tests or data prep there, and neither should you.

A smoke job diagnosed `launch_failed` died on its node before it started (no status, no logs). One such
failure is inconclusive: run `hpclab onboard <cluster>` again (it has no option to exclude a node). If the
next job dies the same way, stop and give both job ids to cluster support; when the two nodes differ, ask
them whether compute nodes can write to the remote root.
