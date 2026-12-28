
# Alphard — Cloud Operations Policy

## General
- Treat this repository as the source of truth.
- Inspect existing code before proposing changes.
- Preserve reproducibility of training experiments.
- Never invent Azure resource IDs, quotas, prices or job statuses.

## Azure permissions
- Use the currently authenticated Microsoft Entra identity.
- Never request Owner or subscription-wide Contributor.
- Prefer resource-group and workspace-scoped permissions.
- Do not create or delete Azure resources without explicit approval.

## Cost controls
- Never launch GPU jobs without explicit approval.
- Never increase GPU node count without approval.
- Never change the subscription spending limit.
- Estimate runtime and cost before each training run.
- Report current compute state and estimated cost before execution.
- Stop or deallocate compute when the approved task is complete.

## Remote execution
- Use SSH keys, never passwords.
- Never expose private keys or tokens.
- Require approval for destructive commands.
- Do not run unrestricted remote shell commands automatically.

## Training
- Preserve checkpoints and optimizer state.
- Record model configuration, dataset version and commit hash.
- Report tokens/sec, VRAM usage, loss and elapsed time.
- Do not overwrite the best checkpoint without approval.
