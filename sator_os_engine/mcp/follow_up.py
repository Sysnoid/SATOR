"""Request body for the study service's follow-up proposal.

The adapter does not run the optimizer. It sends this body to
``POST /v1/projects/{project_id}/proposals``. A stored batch is proposed.
It has not started, and it is not a pending run.
"""

from __future__ import annotations

import copy
from typing import Any


class ProposalInputError(ValueError):
    """The caller left out the revision or the measured objective."""


def proposal_body(
    *,
    expected_revision: int,
    objectives: dict[str, Any],
    plan_id: str | None = None,
    optimization_config: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Copy the agreed proposal request. Omit a plan id the caller did not send."""
    if isinstance(expected_revision, bool) or not isinstance(expected_revision, int) or expected_revision < 1:
        raise ProposalInputError("expected_revision must be the revision from open_project.")
    if not isinstance(objectives, dict) or len(objectives) != 1:
        raise ProposalInputError("Send one objective whose name is the measured outcome.")
    name = next(iter(objectives))
    if not isinstance(name, str) or not name.strip():
        raise ProposalInputError("The objective name is the measured outcome.")
    body: dict[str, Any] = {
        "expected_revision": expected_revision,
        "objectives": copy.deepcopy(objectives),
    }
    if isinstance(plan_id, str) and plan_id.strip():
        body["plan_id"] = plan_id.strip()
    if optimization_config is not None:
        body["optimization_config"] = copy.deepcopy(optimization_config)
    return body
