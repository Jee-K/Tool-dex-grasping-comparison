"""Preserve independently valid arm/finger commands when another command collides."""
import torch


def filter_commands(adapter, checker, requested, dt):
    """Check the exact next motor command, including rate limits and coupling.

    First check the complete request. If blocked, test the arm as one group and
    each hand motor separately in deterministic order. Every accepted group is
    rechecked together with the groups already accepted; combined collisions
    cannot slip through independent checks. No policy parameters are optimized.
    """
    def collisions(motors):
        predicted = adapter.preview(motors, dt)
        return checker.check(adapter.names, predicted[0].cpu().numpy())

    blocked = collisions(requested)
    if not blocked:
        return requested.clone(), {"blocked_request": [], "rejected_groups": [], "accepted_groups": ["arm", *adapter.schema()["joint_names"][6:]]}
    result = adapter.last_target[:, adapter.indices].clone()
    accepted, rejected = [], []
    groups = [("arm", list(range(6)))] + [(name, [i]) for i, name in enumerate(adapter.schema()["joint_names"][6:], start=6)]
    for name, indices in groups:
        if torch.equal(requested[:, indices], result[:, indices]):
            continue
        candidate = result.clone()
        candidate[:, indices] = requested[:, indices]
        conflicts = collisions(candidate)
        if conflicts:
            rejected.append({"group": name, "collisions": conflicts})
        else:
            result = candidate
            accepted.append(name)
    remaining = collisions(result)
    if remaining:
        raise RuntimeError(f"Even the held command is in collision; refusing filtering: {remaining}")
    return result, {"blocked_request": blocked, "rejected_groups": rejected, "accepted_groups": accepted}
