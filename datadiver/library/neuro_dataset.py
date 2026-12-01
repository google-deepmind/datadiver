# Copyright 2026 The datadiver Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""NeuroDataset and BehavioralChoiceDataset core containers and specifications."""

from collections.abc import Callable, Mapping, Sequence
import dataclasses
from typing import Any, Literal, Self, cast, get_args

import chex
from datadiver.library import choice_prediction_dataset
import jax
import jax.numpy as jnp
import numpy as np


DataDict = dict[str, Any]

TaskType = Literal["two_armed_bandit", "novelty_bandit", "twostep"]

PADDING_VALUES: dict[str, Any] = {
    "choice": -1,
    "reward": -1,
    "outcome": -1,
    "novel_option": -1,
    "instructed": False,
    "is_novel": -1,
    "state": -1,
    "subject_id": -1,
    "ignore": True,
    "padding": True,
    "scalars": -1.0,
    "payouts": -1,
}


@dataclasses.dataclass(frozen=True)
class ArgSpec:
  """Specification for one per-trial input argument to an agent function.

  Attributes:
    name: Keyword argument name passed to the model callable.
    dtype: Either `'int'` or `'float'`.
    n_values: Cardinality for discrete `'int'` inputs, or `None` for continuous.
    should_shift: If `True`, the model receives the value from trial `t - 1`
      when predicting trial `t` (e.g. `choice`, `reward`, `outcome`). If
      `False`, the model receives the value from trial `t` (e.g.
      `novel_option`).
  """

  name: str
  dtype: str = "int"
  n_values: int | None = None
  should_shift: bool = True

  def __post_init__(self):
    if self.n_values is not None and self.dtype != "int":
      raise ValueError("n_values is only supported for integer arguments.")

  def to_dict(self) -> dict[str, Any]:
    """Serializes this argument specification to a JSON-compatible dict."""
    return dataclasses.asdict(self)

  @classmethod
  def from_dict(cls, data: Mapping[str, Any]) -> "ArgSpec":
    """Deserializes an `ArgSpec` from a mapping."""
    return cls(
        name=str(data["name"]),
        dtype=str(data.get("dtype", "int")),
        n_values=(
            int(data["n_values"]) if data.get("n_values") is not None else None
        ),
        should_shift=bool(data.get("should_shift", True)),
    )


DEFAULT_AGENT_SIGNATURE: tuple[ArgSpec, ...] = (
    ArgSpec(name="choice", dtype="int", n_values=2, should_shift=True),
    ArgSpec(name="reward", dtype="int", n_values=2, should_shift=True),
)


# TODO(cwendelken): Determine whether it would be OK to derive
# has_subject_index as a property.
@dataclasses.dataclass
class NeuroDataset:
  """Canonical container for multi-session neural and behavioral datasets.

  All experimental data is stored in the canonical `dictionary` mapping from
  feature names (e.g. 'spikes', 'stimulus', 'subject_id', etc.)
  to NumPy arrays with leading dimensions (n_sessions, n_trials, ...).

  Attributes:
    dictionary: Mapping from feature names to NumPy arrays of shape (n_sessions,
      n_trials, ...) or (n_sessions,) for subject_id.
    has_subject_index: Whether sessions belong to indexed multi-session
      subjects.
    task_type: Task family identifier or description.
  """

  dictionary: dict[str, Any]
  has_subject_index: bool = False
  task_type: TaskType | None = None

  # Temporary positional compatibility hook; replaced by explicit __init__ when
  # downstream NeuroDataset callers migrate in a follow-up change.
  def __post_init__(self):
    if isinstance(self.dictionary, list) and isinstance(
        self.has_subject_index, Mapping
    ):
      # Positional backward compatibility: NeuroDataset(sessions, dictionary)
      object.__setattr__(self, "sessions", self.dictionary)
      object.__setattr__(self, "dictionary", dict(self.has_subject_index))
      object.__setattr__(self, "has_subject_index", False)

  @classmethod
  def from_dictionary(
      cls,
      dictionary: Mapping[str, Any],
      agent_signature: Sequence[ArgSpec] | None = None,
      task_type: TaskType | None = None,
      has_subject_index: bool = False,
      **kwargs: Any,
  ) -> Self:
    """Constructs a `NeuroDataset` from an array dictionary."""
    del agent_signature, kwargs
    return cls(
        dictionary=dict(dictionary),
        has_subject_index=has_subject_index,
        task_type=task_type,
    )

  # --- Shape & Cohort Properties ---

  @property
  def n_sessions(self) -> int:
    """Returns the total number of sessions in the dataset."""
    for v in self.dictionary.values():
      if hasattr(v, "shape") and v.ndim >= 1:
        return int(v.shape[0])
    return 0

  @property
  def n_trials(self) -> int:
    """Returns the number of trials per session."""
    for v in self.dictionary.values():
      if hasattr(v, "shape") and v.ndim >= 2:
        return int(v.shape[1])
    return 0

  @property
  def subject_ids(self) -> tuple[int, ...]:
    """Returns sorted unique subject IDs present in the dataset."""
    if "subject_id" in self.dictionary:
      sids = np.asarray(self.dictionary["subject_id"]).reshape(-1)
      return tuple(sorted(int(s) for s in np.unique(sids) if s >= 0))
    return tuple(range(self.n_sessions))

  @property
  def n_subjects(self) -> int:
    """Returns the total count of distinct subjects."""
    return len(self.subject_ids)

  # --- Slicing & Partitioning ---

  def slice(self, slice_fn: Callable[[Any], Any]) -> Self:
    """Applies a session slicing function across all arrays in dictionary."""

    def _slice(arr: Any) -> Any:
      return slice_fn(arr) if isinstance(arr, (np.ndarray, jax.Array)) else arr

    sliced_dict = jax.tree_util.tree_map(_slice, self.dictionary)
    return type(self)(
        dictionary=sliced_dict,
        has_subject_index=self.has_subject_index,
        task_type=self.task_type,
    )

  def get_subject(self, subject_id: int) -> Self:
    """Returns a new dataset restricted to the sessions of a single subject."""
    if "subject_id" in self.dictionary:
      sids = np.asarray(self.dictionary["subject_id"]).reshape(-1)
      inds = np.flatnonzero(sids == int(subject_id))
      if inds.size == 0:
        raise KeyError(
            f"Subject {subject_id} not found in dataset (available:"
            f" {self.subject_ids})."
        )
      return self.slice(lambda x: x[inds])
    sid = int(subject_id)
    if 0 <= sid < self.n_sessions:
      res = self.slice(lambda x: x[sid : sid + 1])
      if "subject_id" not in res.dictionary:
        res.dictionary["subject_id"] = np.array([sid], dtype=int)
      return res
    raise KeyError(
        f"Subject {subject_id} not found in dataset (available:"
        f" {self.subject_ids})."
    )

  def filter_by_subjects(self, subject_ids: Sequence[int]) -> Self:
    """Returns a new dataset restricted to a subset of subjects."""
    if "subject_id" in self.dictionary:
      sids = np.asarray(self.dictionary["subject_id"]).reshape(-1)
      target_set = set(int(s) for s in subject_ids)
      inds = np.flatnonzero(np.isin(sids, list(target_set)))
      return self.slice(lambda x: x[inds])
    target_set = set(int(s) for s in subject_ids)
    inds = [i for i in range(self.n_sessions) if i in target_set]
    res = self.slice(lambda x: x[inds])
    if "subject_id" not in res.dictionary:
      res.dictionary["subject_id"] = np.array(inds, dtype=int)
    return res


@dataclasses.dataclass
class BehavioralChoiceDataset(NeuroDataset):
  """Specialized dataset for discrete choice behavior and agent modeling.

  Extends `NeuroDataset` by requiring discrete choice observations ('choice')
  and providing choice prediction bridges, agent signatures, and trial
  input/target formatting for model fitting.

  Attributes:
    agent_signature: Input specifications for choice prediction models.
  """

  agent_signature: tuple[ArgSpec, ...] = DEFAULT_AGENT_SIGNATURE

  def __post_init__(self):
    super().__post_init__()
    object.__setattr__(self, "agent_signature", tuple(self.agent_signature))
    if "choice" not in self.dictionary:
      if not self.dictionary:
        self.dictionary["choice"] = np.empty((0, 0), dtype=int)
      else:
        raise ValueError(
            "BehavioralChoiceDataset requires a 'choice' field in dictionary."
        )

  @classmethod
  def from_dictionary(
      cls,
      dictionary: Mapping[str, Any],
      agent_signature: Sequence[ArgSpec] | None = None,
      task_type: TaskType | None = None,
      has_subject_index: bool = False,
      **kwargs: Any,
  ) -> Self:
    """Constructs a `BehavioralChoiceDataset` from an array dictionary."""
    del kwargs
    sig = (
        tuple(agent_signature)
        if agent_signature is not None
        else DEFAULT_AGENT_SIGNATURE
    )
    return cls(
        dictionary=dict(dictionary),
        agent_signature=sig,
        has_subject_index=has_subject_index,
        task_type=task_type,
    )

  def slice(self, slice_fn: Callable[[Any], Any]) -> Self:
    """Applies a session slicing function across all arrays in dictionary."""

    def _slice(arr: Any) -> Any:
      return slice_fn(arr) if isinstance(arr, (np.ndarray, jax.Array)) else arr

    sliced_dict = jax.tree_util.tree_map(_slice, self.dictionary)
    return type(self)(
        dictionary=sliced_dict,
        agent_signature=self.agent_signature,
        has_subject_index=self.has_subject_index,
        task_type=self.task_type,
    )

  @property
  def n_arms(self) -> int:
    """Returns the cardinality of discrete choices in the task."""
    for arg in self.agent_signature:
      if arg.name == "choice" and arg.n_values is not None:
        return int(arg.n_values)
    choices = np.asarray(self.dictionary["choice"])
    valid = choices[choices >= 0]
    if valid.size > 0:
      return max(2, int(np.max(valid)) + 1)
    return 3 if self.task_type == "novelty_bandit" else 2

  def to_choice_prediction_dataset(
      self,
      agent_signature: Sequence[ArgSpec] | None = None,
  ) -> choice_prediction_dataset.ChoicePredictionDataset:
    """Converts the behavioral arrays into JAX ChoicePredictionDataset tensors."""
    sig = (
        tuple(agent_signature)
        if agent_signature is not None
        else self.agent_signature
    )
    if not sig and "reward" in self.dictionary:
      sig = DEFAULT_AGENT_SIGNATURE

    if sig:
      input_fields = [a.name for a in sig]
      input_fields_to_shift = [a.name for a in sig if not a.should_shift]
    else:
      input_fields = ["choice"] + (
          ["reward"] if "reward" in self.dictionary else []
      )
      input_fields_to_shift = []

    inputs, targets = (
        choice_prediction_dataset.format_data_for_next_choice_prediction(
            self.dictionary,
            input_fields=input_fields,
            input_fields_to_shift=input_fields_to_shift,
        )
    )
    return choice_prediction_dataset.ChoicePredictionDataset(
        inputs={k: jnp.asarray(v) for k, v in inputs.items()},
        next_choice=jnp.asarray(targets["next_choice"]),
        next_ignore=jnp.asarray(targets["ignore"]),
    )

  # Duck-typing ChoicePredictionDataset interface for direct optimizer use:

  @property
  def inputs(self) -> dict[str, chex.Array]:
    """Trial-aligned input arrays for choice prediction."""
    raw = getattr(self, "_inputs", None)
    if raw is not None:
      return raw
    return self.to_choice_prediction_dataset().inputs

  @inputs.setter
  def inputs(self, value: Any) -> None:
    self._inputs = value

  @property
  def next_choice(self) -> chex.Array:
    """Target discrete choices aligned to each predicted trial."""
    return self.to_choice_prediction_dataset().next_choice

  @property
  def next_ignore(self) -> chex.Array:
    """Boolean ignore mask aligned to each predicted trial."""
    return self.to_choice_prediction_dataset().next_ignore

  @property
  def targets(self) -> dict[str, chex.Array]:
    """Target choice and ignore arrays for model fitting."""
    raw = getattr(self, "_targets", None)
    if raw is not None:
      return raw
    cp_ds = self.to_choice_prediction_dataset()
    return {"next_choice": cp_ds.next_choice, "ignore": cp_ds.next_ignore}

  @targets.setter
  def targets(self, value: Any) -> None:
    self._targets = value


def to_task_type(value: object) -> TaskType:
  """Validates an untyped value (e.g. loaded from JSON) as a `TaskType`."""
  if value not in get_args(TaskType):
    raise ValueError(
        f"Unknown task_type {value!r}; expected one of {get_args(TaskType)}."
    )
  return cast(TaskType, value)

