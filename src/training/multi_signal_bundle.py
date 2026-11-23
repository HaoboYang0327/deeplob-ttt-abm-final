"""Task bundle registry for ABM multi-signal training and TTT."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class MultiSignalTaskBundle:
    """Defines one supported auxiliary-task bundle."""

    bundle_id: str
    bundle_code: str
    task_names: tuple[str, ...]
    loss_weights: tuple[float, ...]
    key_tasks: tuple[str, ...]

    @property
    def n_aux_tasks(self) -> int:
        """Returns the number of auxiliary heads required by the bundle."""
        return len(self.task_names)


DEFAULT_TASK_BUNDLE_ID = "legacy_vnext"
LEGACY_TASK_NAMES = (
    "ofi",
    "depletion",
    "quote_revision",
    "pressure_persistence",
)
SUMMARY_TASK_ORDER = ('ofi', 'depletion', 'pressure_persistence', 'quote_revision')

_TASK_BUNDLES = {'legacy_vnext': MultiSignalTaskBundle(bundle_id='legacy_vnext', bundle_code='L', task_names=LEGACY_TASK_NAMES, loss_weights=(0.15, 0.35, 0.3, 0.2), key_tasks=('depletion', 'pressure_persistence'))}

KNOWN_TASK_NAMES = tuple(
    task_name
    for task_name in SUMMARY_TASK_ORDER
    if any(task_name in bundle.task_names for bundle in _TASK_BUNDLES.values())
)


def get_task_bundle(bundle_id: str) -> MultiSignalTaskBundle:
    """Returns one registered task bundle."""
    if bundle_id not in _TASK_BUNDLES:
        known_bundles = ", ".join(sorted(_TASK_BUNDLES))
        raise ValueError(
            f"Unknown task bundle {bundle_id!r}. "
            f"Expected one of: {known_bundles}."
        )
    return _TASK_BUNDLES[bundle_id]


def get_all_task_bundles() -> tuple[MultiSignalTaskBundle, ...]:
    """Returns all bundles in stable registry order."""
    return tuple(_TASK_BUNDLES.values())


def find_task_bundle_id(
    task_names: tuple[str, ...] | list[str],
) -> str | None:
    """Returns the unique bundle id for an exact task-name sequence."""
    normalized = tuple(task_names)
    for bundle_id, bundle in _TASK_BUNDLES.items():
        if bundle.task_names == normalized:
            return bundle_id
    return None


def sort_task_names(task_names: tuple[str, ...] | list[str]) -> list[str]:
    """Sorts task names for summaries using a stable global order."""
    order = {task_name: index for index, task_name in enumerate(SUMMARY_TASK_ORDER)}
    return sorted(
        task_names,
        key=lambda task_name: (order.get(task_name, len(order)), task_name),
    )


def build_task_metric_template(
    task_names: tuple[str, ...] | list[str],
) -> dict[str, dict[str, float | None]]:
    """Builds an empty nested task-metric mapping."""
    return {
        task_name: {
            "aux_accuracy": None,
            "spearman_loss_main_error": None,
        }
        for task_name in task_names
    }


__all__ = [
    "DEFAULT_TASK_BUNDLE_ID",
    "KNOWN_TASK_NAMES",
    "LEGACY_TASK_NAMES",
    "MultiSignalTaskBundle",
    "SUMMARY_TASK_ORDER",
    "build_task_metric_template",
    "find_task_bundle_id",
    "get_all_task_bundles",
    "get_task_bundle",
    "sort_task_names",
]
