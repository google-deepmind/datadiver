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

"""Core dataset containers and argument specifications for datadiver."""

from collections.abc import Callable, Mapping, Sequence
import dataclasses
from typing import Any, Literal, Self, cast, get_args

from datadiver.library import jax_model_fitting
import jax
import jax.numpy as jnp
import numpy as np


DataDict = dict[str, Any]

# Task families with dedicated environments, plotters, and regressions.
TaskType = Literal['two_armed_bandit', 'novelty_bandit', 'twostep']


def to_task_type(value: object) -> TaskType:
  """Validates an untyped value (e.g. loaded from JSON) as a `TaskType`."""
  if value not in get_args(TaskType):
    raise ValueError(
        f'Unknown task_type {value!r}; expected one of {get_args(TaskType)}.'
    )
  return cast(TaskType, value)

PADDING_VALUES: dict[str, Any] = {
    'choice': -1,
    'reward': -1,
    'outcome': -1,
    'novel_option': -1,
    'instructed': False,
    'is_novel': -1,
    'state': -1,
    'subject_id': -1,
    'ignore': True,
    'padding': True,
    'scalars': -1.0,
    'payouts': -1,
}


@dataclasses.dataclass
class NeuroTimestep:
  """Base class for a single behavioural trial."""


@dataclasses.dataclass(kw_only=True)
class BanditTrial(NeuroTimestep):
  """Single trial from a standard multi-armed bandit task."""

  choice: int
  reward: int | float
  instructed: bool = False
  ignore: bool = False
  scalars: np.ndarray | None = None
  scalar_names: list[str] | None = None
  padding: bool = False


@dataclasses.dataclass(kw_only=True)
class BanditTrialWithNovelOption(BanditTrial):
  """Single trial from a bandit task with a novel option indicator."""

  novel_option: int = 0


@dataclasses.dataclass(kw_only=True)
class BanditTrialWithStimulus(BanditTrial):
  """Single trial from a bandit task with a stimulus field."""

  stimulus: int | float = 0


@dataclasses.dataclass(kw_only=True)
class TwoStepTrial(BanditTrial):
  """Single trial from a two-step decision task with a second-stage outcome."""

  outcome: int = 0


@dataclasses.dataclass
class NeuroSession:
  """A single behavioural session consisting of a sequence of trials."""

  trials: list[NeuroTimestep]
  subject_id: int | None = None

  def get_trial_types(self) -> list[str]:
    """Returns the field names of the trial dataclass in this session."""
    if not self.trials:
      return []
    return list(self.trials[0].__dataclass_fields__.keys())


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
  dtype: str = 'int'
  n_values: int | None = None
  should_shift: bool = True

  def __post_init__(self):
    if self.n_values is not None and self.dtype != 'int':
      raise ValueError('n_values is only supported for integer arguments.')

  def to_dict(self) -> dict[str, Any]:
    """Serializes this argument specification to a JSON-compatible dict."""
    return {
        'name': self.name,
        'dtype': self.dtype,
        'n_values': self.n_values,
        'should_shift': self.should_shift,
    }

  @classmethod
  def from_dict(cls, data: Mapping[str, Any]) -> Self:
    """Deserializes an `ArgSpec` from a mapping."""
    return cls(
        name=str(data['name']),
        dtype=str(data.get('dtype', 'int')),
        n_values=(
            int(data['n_values']) if data.get('n_values') is not None else None
        ),
        should_shift=bool(data.get('should_shift', True)),
    )


DEFAULT_AGENT_SIGNATURE: tuple[ArgSpec, ...] = (
    ArgSpec(name='choice', dtype='int', n_values=2, should_shift=True),
    ArgSpec(name='reward', dtype='int', n_values=2, should_shift=True),
)


@dataclasses.dataclass
class NeuroDataset:
  """Container for a behavioural dataset (single subject or multi-subject).

  Attributes:
    sessions: Hierarchical list of `NeuroSession` objects for trial inspection
      and regression diagnostics.
    dictionary: Mapping from feature names (`'choice'`, `'reward'`, `'ignore'`,
      `'padding'`, `'scalars'`, `'scalar_names'`, optional `'subject_id'`, etc.)
      to numpy arrays of shape `(n_sessions, n_trials, ...)` (or `(n_sessions,)`
      for `'subject_id'`).
    inputs: Optional trial-aligned input dictionary for next-choice prediction.
    targets: Optional target dictionary (`'next_choice'`, `'ignore'`) for
      next-choice prediction.
    agent_signature: Per-trial input arguments expected by model callables.
    has_subject_index: Whether sessions belong to distinct multi-session
      subjects (`True`) or each session is treated as an unindexed session in a
      pooled dataset (`False`).
    task_type: Explicit task family identifier (e.g. `'two_armed_bandit'`,
      `'novelty_bandit'`, `'twostep'`).
  """

  sessions: list[NeuroSession]
  dictionary: DataDict
  inputs: dict[str, np.ndarray] | None = None
  targets: dict[str, np.ndarray] | None = None
  agent_signature: tuple[ArgSpec, ...] = ()
  has_subject_index: bool = False
  task_type: TaskType | None = None

  def __post_init__(self):
    self.agent_signature = tuple(self.agent_signature)
    if (
        self.inputs is None
        and self.targets is None
        and self.agent_signature
        and 'choice' in self.dictionary
        and ('ignore' in self.dictionary or 'padding' in self.dictionary)
        and np.asarray(self.dictionary['choice']).ndim == 2
        and np.asarray(self.dictionary['choice']).shape[1] >= 2
        and all(a.name in self.dictionary for a in self.agent_signature)
    ):
      from datadiver.library import dataset_utils  # pylint: disable=g-import-not-at-top

      self.inputs, self.targets = (
          dataset_utils.format_data_for_next_choice_prediction(
              self.dictionary,
              input_fields=[a.name for a in self.agent_signature],
              input_fields_to_shift=[
                  a.name for a in self.agent_signature if not a.should_shift
              ],
          )
      )

  @property
  def n_arms(self) -> int:
    """Returns the number of discrete actions in the dataset."""
    for arg in self.agent_signature:
      if arg.name == 'choice' and arg.n_values is not None:
        return int(arg.n_values)
    if 'choice' in self.dictionary:
      choices = np.asarray(self.dictionary['choice'])
      valid = choices[choices >= 0]
      if valid.size > 0:
        return max(2, int(np.max(valid)) + 1)
    return 3 if self.task_type == 'novelty_bandit' else 2

  @property
  def subject_ids(self) -> tuple[int, ...]:
    """Returns sorted subject IDs present in the dataset."""
    if 'subject_id' in self.dictionary:
      sids = np.asarray(self.dictionary['subject_id'], dtype=int).reshape(-1)
      return tuple(sorted(int(s) for s in np.unique(sids) if s >= 0))
    sess_sids = [
        s.subject_id for s in self.sessions if s.subject_id is not None
    ]
    if sess_sids:
      return tuple(sorted(set(int(s) for s in sess_sids if s >= 0)))
    if 'choice' in self.dictionary:
      return tuple(range(np.asarray(self.dictionary['choice']).shape[0]))
    return tuple(range(len(self.sessions)))

  @property
  def n_subjects(self) -> int:
    """Returns the number of subjects in the dataset."""
    return len(self.subject_ids)

  def get_subject(self, subject_id: int) -> Self:
    """Returns a `NeuroDataset` sliced to the sessions of `subject_id`."""
    if 'subject_id' in self.dictionary:
      sids = np.asarray(self.dictionary['subject_id'], dtype=int).reshape(-1)
      inds = np.flatnonzero(sids == int(subject_id))
      if inds.size == 0:
        raise KeyError(
            f'Subject {subject_id} not found in dataset (available: '
            f'{self.subject_ids}).'
        )
      return self.slice(lambda x: x[inds])
    sess_sids = [s.subject_id for s in self.sessions]
    if any(s is not None for s in sess_sids):
      inds = np.array(
          [i for i, s in enumerate(sess_sids) if s == int(subject_id)],
          dtype=int,
      )
      if inds.size == 0:
        raise KeyError(
            f'Subject {subject_id} not found in dataset (available: '
            f'{self.subject_ids}).'
        )
      return self.slice(lambda x: x[inds])
    n_sess = (
        np.asarray(self.dictionary['choice']).shape[0]
        if 'choice' in self.dictionary
        else len(self.sessions)
    )
    if 0 <= int(subject_id) < n_sess:
      sid = int(subject_id)
      return self.slice(lambda x: x[sid : sid + 1])
    raise KeyError(
        f'Subject {subject_id} not found in dataset (available: '
        f'{self.subject_ids}).'
    )

  def slice(self, slice_fn: Callable[[Any], Any]) -> Self:
    """Selects a subset of sessions using `slice_fn`."""
    sessions: list[NeuroSession] = []
    if self.sessions:
      inds = np.asarray(slice_fn(np.arange(len(self.sessions)))).reshape(-1)
      sessions = [self.sessions[int(i)] for i in inds.tolist()]

    def _slice_arrays(x: Any) -> Any:
      if isinstance(x, (np.ndarray, jax.Array)):
        return slice_fn(x)
      return x

    dictionary = jax.tree_util.tree_map(_slice_arrays, self.dictionary)
    inputs = (
        jax.tree_util.tree_map(slice_fn, self.inputs)
        if self.inputs is not None
        else None
    )
    targets = (
        jax.tree_util.tree_map(slice_fn, self.targets)
        if self.targets is not None
        else None
    )
    return type(self)(
        sessions=sessions,
        dictionary=dictionary,
        inputs=inputs,
        targets=targets,
        agent_signature=self.agent_signature,
        has_subject_index=self.has_subject_index,
        task_type=self.task_type,
    )

  def to_choice_prediction_dataset(
      self,
      agent_signature: Sequence[ArgSpec] | None = None,
  ) -> jax_model_fitting.ChoicePredictionDataset:
    """Converts this dataset into a `ChoicePredictionDataset` for fitting."""
    from datadiver.library import dataset_utils  # pylint: disable=g-import-not-at-top

    if (
        agent_signature is None
        and self.inputs is not None
        and self.targets is not None
    ):
      return jax_model_fitting.ChoicePredictionDataset(
          inputs={k: jnp.asarray(v) for k, v in self.inputs.items()},
          next_choice=jnp.asarray(self.targets['next_choice']),
          next_ignore=jnp.asarray(self.targets['ignore']),
      )
    sig = (
        tuple(agent_signature)
        if agent_signature is not None
        else self.agent_signature
    )
    if not sig:
      raise ValueError(
          'agent_signature must be set on NeuroDataset or passed explicitly to '
          'to_choice_prediction_dataset.'
      )
    input_fields = [a.name for a in sig]
    input_fields_to_shift = [a.name for a in sig if not a.should_shift]
    inputs, targets = dataset_utils.format_data_for_next_choice_prediction(
        self.dictionary,
        input_fields=input_fields,
        input_fields_to_shift=input_fields_to_shift,
    )
    return jax_model_fitting.ChoicePredictionDataset(
        inputs={k: jnp.asarray(v) for k, v in inputs.items()},
        next_choice=jnp.asarray(targets['next_choice']),
        next_ignore=jnp.asarray(targets['ignore']),
    )


# Alias for external callers and documentation.
ExperimentDataset = NeuroDataset
