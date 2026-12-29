# Copyright 2026 DeepMind Technologies Limited.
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

"""Closed-loop synthetic environments and rollout generation for datadiver."""

from collections.abc import Callable, Mapping, Sequence
import copy
import dataclasses
from typing import Any, TypeVar

import chex
from datadiver.library import dataset_utils
from datadiver.library import neuro_dataset
from datadiver.library import types
import jax
import jax.numpy as jnp
import numpy as np


_DatasetT = TypeVar('_DatasetT', bound=neuro_dataset.NeuroDataset)


class NoMoreTrialsInSessionError(ValueError):
  """Raised when stepping an environment past the end of a session."""


class NoMoreSessionsInDatasetError(ValueError):
  """Raised when advancing an environment past the last session."""


class _EnvironmentPayoutMatrix:
  """Bandit environment driven by a per-session, per-trial payout matrix."""

  def __init__(
      self,
      payout_matrix: np.ndarray,
      instructed_matrix: np.ndarray | None = None,
  ):
    self._n_arms = payout_matrix.shape[2]
    self._payout_matrix = payout_matrix
    self._n_sessions = payout_matrix.shape[0]
    self._n_trials = payout_matrix.shape[1]

    if instructed_matrix is not None:
      self._instructed_matrix = instructed_matrix
    else:
      self._instructed_matrix = np.full(
          (self._n_sessions, self._n_trials), np.nan
      )

    self._current_session = -1
    self._current_trial = 0

  @property
  def n_arms(self) -> int:
    return self._n_arms

  def new_session(self) -> None:
    self._current_session += 1
    if self._current_session >= self._n_sessions:
      raise NoMoreSessionsInDatasetError(
          'No more sessions in dataset. '
          f'Current session {self._current_session} is out of range '
          f'[0, {self._n_sessions - 1})'
      )
    self._current_trial = 0

  def step(self, attempted_choice: int) -> tuple[int, float | int, int]:
    """Steps one trial, applying any instruction and returning the reward."""
    if attempted_choice == -1:
      return -1, -1, -1

    if attempted_choice not in range(self.n_arms):
      raise ValueError(
          f'choice given was {attempted_choice}, but must be one of '
          f'{list(range(self.n_arms))}.'
      )

    if self._current_trial >= self._n_trials:
      raise NoMoreTrialsInSessionError(
          'No more trials in session. '
          f'Current trial {self._current_trial} is out of range '
          f'[0, {self._n_trials})'
      )

    instruction = self._instructed_matrix[
        self._current_session, self._current_trial
    ]
    instructed = not np.isnan(instruction)
    choice = int(instruction) if instructed else attempted_choice
    reward = self._payout_matrix[
        self._current_session, self._current_trial, choice
    ]
    self._current_trial += 1
    return choice, reward.item(), int(instructed)

  @property
  def payout(self) -> np.ndarray:
    """Returns possible payouts for current session and trial across actions."""
    return self._payout_matrix[
        self._current_session, self._current_trial, :
    ].copy()


@dataclasses.dataclass(frozen=True)
class RolloutEnvArrays:
  """Dense per-session arrays exported by `PayoutMatrixObservationEnvironment`."""

  payouts: np.ndarray  # (n_sessions, n_trials, n_arms)
  instructed_choice: np.ndarray  # (n_sessions, n_trials) int32, -1 if free
  padding: np.ndarray  # (n_sessions, n_trials) bool
  use_baiting: bool
  baiting: np.ndarray  # (n_sessions, n_trials) bool
  bait_draws: np.ndarray  # (n_sessions, n_trials, n_arms) float32
  obs_for_agent: dict[str, np.ndarray]  # aligned to the trial agent consumes
  obs_raw: dict[str, np.ndarray]  # original trial alignment for output dataset
  congruent: np.ndarray | None = None  # (n_sessions, n_trials) bool for twostep


class PayoutMatrixObservationEnvironment(_EnvironmentPayoutMatrix):
  """Bandit environment driven by a per-session, per-trial payout matrix.

  Extends `_EnvironmentPayoutMatrix` with post-session padding masks, per-trial
  extra observations (such as `novel_option`), and optional baited-arm reward
  accumulation.
  """

  def __init__(
      self,
      payouts: np.ndarray | None = None,
      instructed: np.ndarray | None = None,
      padding: np.ndarray | None = None,
      observation: Mapping[str, np.ndarray] | None = None,
      observation_should_shift: Mapping[str, bool] | None = None,
      *,
      payout_matrix: np.ndarray | None = None,
      instructed_matrix: np.ndarray | None = None,
      padding_matrix: np.ndarray | None = None,
      observations: Mapping[str, np.ndarray] | None = None,
      reward_probs: np.ndarray | None = None,
      baiting: np.ndarray | None = None,
      rng_seed: int = 0,
  ):
    """Initializes the environment from session payout and context arrays.

    Args:
      payouts: Array of shape `(n_sessions, n_trials, n_arms)` containing binary
        or scalar payouts for each arm on each trial (alias: `payout_matrix`).
      instructed: Optional array of shape `(n_sessions, n_trials)` where `NaN`
        indicates a free-choice trial and an integer `0..n_arms - 1` forces that
        choice (alias: `instructed_matrix`).
      padding: Optional boolean mask of shape `(n_sessions, n_trials)` where
        `True` marks post-session padding trials (alias: `padding_matrix`).
      observation: Optional mapping from observation name to per-trial array of
        shape `(n_sessions, n_trials, ...)` (alias: `observations`).
      observation_should_shift: Optional mapping indicating whether each
        observation in `observation` is aligned with the next trial (`True`) or
        the just-completed trial (`False`).
      payout_matrix: Alias for `payouts`.
      instructed_matrix: Alias for `instructed`.
      padding_matrix: Alias for `padding`.
      observations: Alias for `observation`.
      reward_probs: Optional array of shape `(n_sessions, n_trials, n_arms)` of
        arm reward probabilities, used when `baiting` is enabled.
      baiting: Optional boolean array of shape `(n_sessions, n_trials)` enabling
        baited-arm reward accumulation.
      rng_seed: Random seed for baited-arm reward sampling.
    """
    raw_payouts = payouts if payouts is not None else payout_matrix
    if raw_payouts is None:
      raise ValueError('payouts (or payout_matrix) must be provided.')
    resolved_payouts = np.asarray(raw_payouts).copy()
    if resolved_payouts.ndim != 3:
      raise ValueError(
          f'payouts must have shape (n_sessions, n_trials, n_arms); got '
          f'{resolved_payouts.shape}.'
      )
    raw_instructed = (
        instructed if instructed is not None else instructed_matrix
    )
    resolved_instructed = (
        np.asarray(raw_instructed, dtype=float).copy()
        if raw_instructed is not None
        else None
    )
    super().__init__(
        payout_matrix=resolved_payouts,
        instructed_matrix=resolved_instructed,
    )

    raw_padding = padding if padding is not None else padding_matrix
    self._padding = (
        np.asarray(raw_padding, dtype=bool).copy()
        if raw_padding is not None
        else None
    )
    raw_obs = observation if observation is not None else observations
    self._observation: dict[str, np.ndarray] = (
        {k: np.asarray(v).copy() for k, v in raw_obs.items()}
        if raw_obs is not None
        else {}
    )
    if observation_should_shift is None:
      self._observation_should_shift = {k: False for k in self._observation}
    else:
      self._observation_should_shift = dict(observation_should_shift)

    for k, field in self._observation.items():
      if field.shape[:2] != (self._n_sessions, self._n_trials):
        raise ValueError(
            f'Observation {k!r} has shape {field.shape}, expected leading '
            f'shape ({self._n_sessions}, {self._n_trials}).'
        )

    self._reward_probs = (
        np.asarray(reward_probs, dtype=float).copy()
        if reward_probs is not None
        else None
    )
    self._baiting = (
        np.asarray(baiting, dtype=bool).copy() if baiting is not None else None
    )
    self._rng = np.random.RandomState(rng_seed)
    self._baited_rewards = np.zeros(self.n_arms, dtype=int)

  @property
  def n_sessions(self) -> int:
    """Returns the number of sessions in the environment."""
    return self._n_sessions

  @property
  def n_trials(self) -> int:
    """Returns the maximum number of trials per session."""
    return self._n_trials

  @property
  def observation_names(self) -> list[str]:
    """Returns the names of extra per-trial observations."""
    return list(self._observation.keys())

  def new_session(self) -> None:
    """Advances the environment to the start of the next session."""
    if self._current_session + 1 >= self._n_sessions:
      self._current_session = -1
    super().new_session()
    if self._baiting is not None and self._reward_probs is not None:
      probs0 = np.clip(
          self._reward_probs[self._current_session, 0], 0.0, 1.0
      )
      self._baited_rewards = self._rng.binomial(1, probs0)
    else:
      self._baited_rewards = np.zeros(self.n_arms, dtype=int)

  def is_padding(self, session: int, trial: int) -> bool:
    """Returns whether `(session, trial)` is a padded trial."""
    if self._padding is None:
      return False
    return bool(self._padding[session, trial])

  def current_observation(self) -> dict[str, Any]:
    """Returns the observation dict after the most recent `step()` call.

    Before trial 0 has been stepped (`_current_trial == 0`), returns only
    observations with `observation_should_shift[k] == True` (such as
    `novel_option` for trial 0). After trial `t` has been stepped
    (`_current_trial == t + 1`), returns trial `t`'s value for unshifted
    observations (such as `outcome`) and trial `t + 1`'s value for next-trial
    observations (such as `novel_option`).
    """
    if self._current_trial == 0:
      return {
          k: v[self._current_session, 0]
          for k, v in self._observation.items()
          if self._observation_should_shift.get(k, False)
      }
    completed_trial = self._current_trial - 1
    obs: dict[str, Any] = {}
    for k, v in self._observation.items():
      if self._observation_should_shift.get(k, False):
        next_trial = completed_trial + 1
        if next_trial < self._n_trials and not self.is_padding(
            self._current_session, next_trial
        ):
          obs[k] = v[self._current_session, next_trial]
        else:
          obs[k] = -1 * np.ones_like(v[self._current_session, 0])
      else:
        obs[k] = v[self._current_session, completed_trial]
    return obs

  def step(self, attempted_choice: int) -> tuple[int, float | int, int]:
    """Executes one environment trial and advances the trial counter.

    Args:
      attempted_choice: Action index selected by the agent (`0..n_arms - 1`).

    Returns:
      A tuple `(actual_choice, reward, instructed)` for the completed trial.

    Raises:
      NoMoreTrialsInSessionError: If the session has already ended.
    """
    if self._current_trial >= self._n_trials:
      raise NoMoreTrialsInSessionError(
          'No more trials in session. '
          f'Current trial {self._current_trial} is out of range '
          f'[0, {self._n_trials})'
      )
    if attempted_choice == -1 or self.is_padding(
        self._current_session, self._current_trial
    ):
      self._current_trial += 1
      return -1, -1, 0

    is_baited = (
        self._baiting is not None
        and self._reward_probs is not None
        and bool(self._baiting[self._current_session, self._current_trial])
    )
    if is_baited and self._reward_probs is not None:
      self._payout_matrix[
          self._current_session, self._current_trial, :
      ] = self._baited_rewards

    choice, reward, instructed = super().step(attempted_choice)

    if is_baited and self._reward_probs is not None and choice >= 0:
      self._baited_rewards[choice] = 0
      if self._current_trial < self._n_trials and not self.is_padding(
          self._current_session, self._current_trial
      ):
        next_probs = np.clip(
            self._reward_probs[self._current_session, self._current_trial],
            0.0,
            1.0,
        )
        new_draws = self._rng.binomial(1, next_probs)
        self._baited_rewards = np.maximum(self._baited_rewards, new_draws)

    return choice, reward, instructed

  def export_rollout_arrays(
      self, n_sessions: int, n_trials: int
  ) -> RolloutEnvArrays:
    """Exports dense arrays for vectorized closed-loop rollouts."""
    sess_idx = np.arange(n_sessions) % self._n_sessions
    payouts = np.asarray(self._payout_matrix[sess_idx, :n_trials, :])

    if self._instructed_matrix is not None:
      raw_inst = np.asarray(
          self._instructed_matrix[sess_idx, :n_trials], dtype=float
      )
      instructed_choice = np.where(np.isnan(raw_inst), -1, raw_inst).astype(
          np.int32
      )
    else:
      instructed_choice = np.full((n_sessions, n_trials), -1, dtype=np.int32)

    if self._padding is not None:
      raw_pad = np.asarray(self._padding[sess_idx, :n_trials], dtype=bool)
      # Match `if env.is_padding(s, t): break` by marking all trailing trials
      # after the first padded trial as padded.
      padding = np.maximum.accumulate(raw_pad, axis=1)
    else:
      padding = np.zeros((n_sessions, n_trials), dtype=bool)

    if self._baiting is not None and self._reward_probs is not None:
      use_baiting = True
      baiting = np.asarray(self._baiting[sess_idx, :n_trials], dtype=bool)
      probs = np.clip(
          np.nan_to_num(
              np.asarray(
                  self._reward_probs[sess_idx, :n_trials, :], dtype=float
              ),
              nan=0.0,
          ),
          0.0,
          1.0,
      )
      bait_draws = self._rng.binomial(1, probs).astype(np.float32)
    else:
      use_baiting = False
      baiting = np.zeros((n_sessions, n_trials), dtype=bool)
      bait_draws = np.zeros(
          (n_sessions, n_trials, self.n_arms), dtype=np.float32
      )

    obs_for_agent: dict[str, np.ndarray] = {}
    obs_raw: dict[str, np.ndarray] = {}
    for k, arr_full in self._observation.items():
      arr = np.asarray(arr_full[sess_idx, :n_trials]).copy()
      obs_raw[k] = arr
      if self._observation_should_shift.get(k, False):
        obs_for_agent[k] = arr
      else:
        obs_for_agent[k] = np.concatenate([arr[:, :1], arr[:, :-1]], axis=1)

    return RolloutEnvArrays(
        payouts=payouts,
        instructed_choice=instructed_choice,
        padding=padding,
        use_baiting=use_baiting,
        baiting=baiting,
        bait_draws=bait_draws,
        obs_for_agent=obs_for_agent,
        obs_raw=obs_raw,
    )


class TwoStepEnvironment(PayoutMatrixObservationEnvironment):
  """Environment for the two-step decision task with common/rare transitions."""

  def __init__(
      self,
      payouts: np.ndarray | None = None,
      congruent: np.ndarray | None = None,
      instructed: np.ndarray | None = None,
      padding: np.ndarray | None = None,
      *,
      payout_matrix: np.ndarray | None = None,
      instructed_matrix: np.ndarray | None = None,
      padding_matrix: np.ndarray | None = None,
  ):
    """Initializes the two-step environment from payouts and congruency."""
    if congruent is None:
      raise ValueError('congruent must be provided for TwoStepEnvironment.')
    outcomes = -1 * np.ones_like(congruent, dtype=int)
    super().__init__(
        payouts=payouts,
        instructed=instructed,
        padding=padding,
        payout_matrix=payout_matrix,
        instructed_matrix=instructed_matrix,
        padding_matrix=padding_matrix,
        observation={'outcome': outcomes},
        observation_should_shift={'outcome': False},
    )
    self._congruent = np.asarray(congruent, dtype=bool).copy()

  def current_observation(self) -> dict[str, Any]:
    """Returns the second-stage outcome observation for the completed trial."""
    if self._current_trial == 0:
      return {}
    if self._current_trial >= self._n_trials or self.is_padding(
        self._current_session, self._current_trial
    ):
      return {'outcome': -1}
    return super().current_observation()

  def step(self, attempted_choice: int) -> tuple[int, float | int, int]:
    """Steps first-stage choice, samples second-stage outcome, and gets reward."""
    if self._current_trial >= self._n_trials:
      raise NoMoreTrialsInSessionError(
          'No more trials in session. '
          f'Current trial {self._current_trial} is out of range '
          f'[0, {self._n_trials})'
      )
    if attempted_choice == -1 or self.is_padding(
        self._current_session, self._current_trial
    ):
      self._current_trial += 1
      return -1, -1, 0

    choice, _, instructed = super().step(attempted_choice)
    trial = self._current_trial - 1
    is_congruent = bool(self._congruent[self._current_session, trial])
    outcome = choice if is_congruent else (1 - choice)
    self._observation['outcome'][self._current_session, trial] = outcome
    reward = self._payout_matrix[self._current_session, trial, outcome].item()
    return choice, reward, instructed

  def export_rollout_arrays(
      self, n_sessions: int, n_trials: int
  ) -> RolloutEnvArrays:
    """Exports dense arrays including two-step transition congruency."""
    base = super().export_rollout_arrays(n_sessions, n_trials)
    sess_idx = np.arange(n_sessions) % self._n_sessions
    congruent = np.asarray(self._congruent[sess_idx, :n_trials], dtype=bool)
    obs_for_agent = {
        k: v for k, v in base.obs_for_agent.items() if k != 'outcome'
    }
    return dataclasses.replace(
        base, obs_for_agent=obs_for_agent, congruent=congruent
    )


def convert_features_to_scalars(
    feature_names: Sequence[str], all_features: Mapping[str, np.ndarray]
) -> tuple[np.ndarray, list[str]]:
  """Flattens named feature arrays into a single `scalars` tensor and names."""
  scalar_names: list[str] = []
  all_scalars: list[np.ndarray] = []
  for k in feature_names:
    feat = np.asarray(all_features[k])
    if feat.ndim == 2:
      feat = feat[..., None]
    all_scalars.append(feat)
    scalar_names.extend([f'{k}_{i}' for i in range(feat.shape[-1])])
  merged = np.concatenate(all_scalars, axis=-1)
  return merged, scalar_names


def _merge_scalars(
    scalars_to_add: np.ndarray | None,
    scalar_names_to_add: Sequence[str] | None,
    all_scalars: np.ndarray | None,
    scalar_names: list[str] | None,
) -> tuple[np.ndarray | None, list[str] | None]:
  """Merges original dataset scalars with newly recorded rollout scalars."""
  if scalars_to_add is None or scalar_names_to_add is None:
    return all_scalars, scalar_names
  names_to_add = [str(s) for s in scalar_names_to_add]
  if all_scalars is None or scalar_names is None:
    return np.asarray(scalars_to_add), names_to_add
  if scalars_to_add.shape[:-1] != all_scalars.shape[:-1]:
    raise ValueError(
        'scalars_to_add and all_scalars must have the same leading shape; got '
        f'{scalars_to_add.shape[:-1]} vs {all_scalars.shape[:-1]}.'
    )
  all_scalar_arrays = [
      all_scalars[..., i] for i in range(all_scalars.shape[-1])
  ]
  all_scalar_names = list(scalar_names)
  for idx, name in enumerate(names_to_add):
    if name not in all_scalar_names:
      all_scalar_names.append(name)
      all_scalar_arrays.append(scalars_to_add[..., idx])
  return np.stack(all_scalar_arrays, axis=-1), all_scalar_names


def environment_from_dataset(
    dataset: neuro_dataset.NeuroDataset,
    observation_names: Sequence[str] | None = None,
    observation_should_shift: Sequence[bool] | None = None,
    rng_seed: int = 0,
    *,
    task_type: types.TaskType | None = None,
) -> PayoutMatrixObservationEnvironment:
  """Constructs a closed-loop environment from a behavioural dataset.

  Args:
    dataset: Source behavioural dataset providing session dimensions, reward
      probabilities or payouts, padding, and task-specific context.
    observation_names: Optional explicit list of dictionary keys to expose as
      environment observations. If `None`, configured from `task_type` /
      `dataset.task_type`.
    observation_should_shift: Optional list of booleans aligned with
      `observation_names` indicating whether each observation is shifted to the
      next trial.
    rng_seed: Random seed for sampling unchosen-arm payouts.
    task_type: Optional explicit task family override (defaults to
      `dataset.task_type`).

  Returns:
    A `PayoutMatrixObservationEnvironment` (or `TwoStepEnvironment` for
    two-step tasks).
  """
  dictionary = dataset.dictionary
  if 'choice' not in dictionary:
    raise ValueError("Dataset dictionary must contain 'choice'.")
  choices = np.asarray(dictionary['choice'])
  rewards = (
      np.asarray(dictionary['reward'])
      if 'reward' in dictionary
      else np.zeros_like(choices)
  )
  n_sessions, n_trials = choices.shape
  rng = np.random.RandomState(rng_seed)

  if task_type is None:
    task_type = dataset.task_type
  n_arms = getattr(dataset, 'n_arms', None)
  padding = dataset_utils.padding_matrix(dictionary)

  reward_probs: np.ndarray | None = None
  payouts: np.ndarray | None = None

  if 'scalars' in dictionary and 'scalar_names' in dictionary:
    scalar_names = [str(s) for s in dictionary['scalar_names']]
    scalars = np.asarray(dictionary['scalars'])
    payout_inds = [
        i for i, s in enumerate(scalar_names) if s.startswith('payout')
    ]
    reward_probs_inds = [
        i for i, s in enumerate(scalar_names) if s.startswith('reward_prob')
    ]
    if payout_inds:
      payouts = scalars[..., payout_inds].copy()
    elif reward_probs_inds:
      reward_probs = scalars[..., reward_probs_inds].astype(float).copy()

  if payouts is not None:
    n_arms = payouts.shape[-1]
  elif reward_probs is not None:
    n_arms = reward_probs.shape[-1]

  if n_arms is None:
    min_arms = 3 if task_type == 'novelty_bandit' else 2
    valid_choices = choices[choices >= 0]
    n_arms = (
        max(min_arms, int(np.max(valid_choices)) + 1)
        if valid_choices.size > 0
        else min_arms
    )

  if payouts is None and reward_probs is None:
    # Fallback when reward_probs were not stored in scalars: estimate empirical
    # arm reward probability per session (defaulting to 0.5).
    reward_probs = np.full((n_sessions, n_trials, n_arms), 0.5, dtype=float)
    for sess in range(n_sessions):
      valid = (
          ~padding[sess] if padding is not None else (choices[sess] != -1)
      )
      for arm in range(n_arms):
        arm_mask = valid & (choices[sess] == arm)
        if np.any(arm_mask):
          reward_probs[sess, :, arm] = float(np.mean(rewards[sess, arm_mask]))

  if payouts is None and reward_probs is not None:
    clipped_probs = np.clip(np.nan_to_num(reward_probs, nan=0.0), 0.0, 1.0)
    is_float_reward = np.issubdtype(rewards.dtype, np.floating)
    payout_dtype = float if is_float_reward else int
    payouts = rng.binomial(1, clipped_probs).astype(payout_dtype)
    target_choices = (
        np.asarray(dictionary['outcome'])
        if (task_type == 'twostep' and 'outcome' in dictionary)
        else choices
    )
    valid_mask = (
        ~padding
        if padding is not None
        else np.ones((n_sessions, n_trials), dtype=bool)
    )
    for arm in range(n_arms):
      chosen_arm = valid_mask & (target_choices == arm)
      payouts[chosen_arm, arm] = rewards[chosen_arm].astype(payout_dtype)
    if padding is not None:
      payouts[padding] = -1.0 if is_float_reward else -1

  assert payouts is not None

  instructed_matrix = np.full((n_sessions, n_trials), np.nan)
  if 'instructed' in dictionary:
    inst_arr = np.asarray(dictionary['instructed'])
    forced = inst_arr.astype(int) >= 1
    instructed_matrix[forced] = choices[forced]

  if task_type == 'twostep' and observation_names is None:
    if 'congruent' in dictionary:
      congruent = np.asarray(dictionary['congruent'], dtype=bool)
    elif 'outcome' in dictionary:
      congruent = choices == np.asarray(dictionary['outcome'])
    else:
      congruent = rng.binomial(1, 0.8, size=(n_sessions, n_trials)).astype(bool)
    return TwoStepEnvironment(
        payouts=payouts,
        congruent=congruent,
        instructed=instructed_matrix,
        padding=padding,
    )

  observation: dict[str, np.ndarray] | None = None
  observation_should_shift_dict: dict[str, bool] | None = None
  if observation_names is not None:
    observation = {k: np.asarray(dictionary[k]) for k in observation_names}
    if observation_should_shift is not None:
      observation_should_shift_dict = {
          k: bool(v)
          for k, v in zip(observation_names, observation_should_shift)
      }
  elif task_type == 'novelty_bandit' and 'novel_option' in dictionary:
    observation = {'novel_option': np.asarray(dictionary['novel_option'])}
    observation_should_shift_dict = {'novel_option': True}

  baiting = (
      np.asarray(dictionary['baiting'], dtype=bool)
      if 'baiting' in dictionary
      else None
  )
  return PayoutMatrixObservationEnvironment(
      payouts=payouts,
      instructed=instructed_matrix,
      padding=padding,
      observation=observation,
      observation_should_shift=observation_should_shift_dict,
      reward_probs=reward_probs,
      baiting=baiting,
      rng_seed=rng_seed,
  )


def _rollout_payout_matrix_env_vectorized(
    agent_fun: Callable[..., tuple[chex.Array, Any]],
    agent_params: chex.ArrayTree | None,
    env: PayoutMatrixObservationEnvironment,
    n_sessions: int,
    n_trials: int,
    rng_key: chex.PRNGKey,
    init_agent_state: Any,
    reward_attr_name: str | None,
) -> tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    dict[str, np.ndarray],
]:
  """Vectorized `jax.vmap` + `jax.lax.scan` rollout for payout-matrix envs.

  Executes all sessions in parallel under a single JIT-compiled XLA call.
  Trial 0 uses a uniform random choice, and trial 1 runs outside `lax.scan` so
  `init_agent_state=None` is initialized to a concrete PyTree before scanning
  trials `2..n_trials - 1`.

  Args:
    agent_fun: Choice prediction model callable.
    agent_params: Parameter vector or PyTree for `agent_fun`.
    env: `PayoutMatrixObservationEnvironment` (or `TwoStepEnvironment`).
    n_sessions: Number of sessions to simulate.
    n_trials: Number of trials per session.
    rng_key: JAX PRNGKey for stochastic action sampling.
    init_agent_state: Initial agent state at trial 0 (or `None`).
    reward_attr_name: Optional environment attribute name (e.g. `'payout'`).

  Returns:
    Tuple `(choices, rewards, instructed, padding, stacked_features)` with
    leading shape `(n_sessions, n_trials)`.

  Raises:
    NoMoreTrialsInSessionError: If `n_trials` exceeds `env.n_trials`.
    ValueError: If `n_sessions <= 0`, `n_trials <= 0`, or `reward_attr_name` is
      not `None` or `'payout'`.
  """
  if n_sessions <= 0 or n_trials <= 0:
    raise ValueError(
        f'n_sessions and n_trials must be positive; got n_sessions={n_sessions}'
        f', n_trials={n_trials}.'
    )
  if reward_attr_name not in (None, 'payout'):
    raise ValueError(
        f"reward_attr_name must be None or 'payout'; got {reward_attr_name!r}."
    )
  if n_trials > env.n_trials:
    raise NoMoreTrialsInSessionError(
        f'Requested n_trials={n_trials} exceeds env.n_trials={env.n_trials}.'
    )
  n_arms = env.n_arms
  env_arrays = env.export_rollout_arrays(n_sessions, n_trials)
  payouts_np = env_arrays.payouts
  reward_is_float = np.issubdtype(payouts_np.dtype, np.floating)
  jax_reward_dtype = jnp.float32 if reward_is_float else jnp.int32
  payouts = jnp.asarray(payouts_np, dtype=jax_reward_dtype)
  inst_choice = jnp.asarray(env_arrays.instructed_choice)
  pad_np = env_arrays.padding
  padding = jnp.asarray(pad_np)
  use_baiting = env_arrays.use_baiting
  baiting = jnp.asarray(env_arrays.baiting)
  bait_draws = jnp.asarray(env_arrays.bait_draws, dtype=jax_reward_dtype)
  use_twostep = env_arrays.congruent is not None
  congruent = (
      jnp.asarray(env_arrays.congruent, dtype=bool)
      if env_arrays.congruent is not None
      else jnp.ones((n_sessions, n_trials), dtype=bool)
  )
  obs_names = list(env_arrays.obs_raw.keys())
  obs_for_agent: dict[str, jax.Array] = {
      k: jnp.asarray(v) for k, v in env_arrays.obs_for_agent.items()
  }

  def _flatten_state_jax(state: Any) -> jax.Array:
    leaves = jax.tree_util.tree_leaves(state)
    if not leaves:
      return jnp.full((1,), jnp.nan, dtype=jnp.float32)
    return jnp.concatenate(
        [jnp.asarray(leaf, dtype=jnp.float32).reshape(-1) for leaf in leaves]
    )

  def _apply_env_step(
      attempted: jax.Array,
      payout_t: jax.Array,
      inst_t: jax.Array,
      pad_t: jax.Array,
      bait_t: jax.Array,
      baited: jax.Array,
      next_bait_draw: jax.Array,
      congruent_t: jax.Array,
  ) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
    eff_payout = jnp.where(bait_t, baited, payout_t)
    is_inst = inst_t >= 0
    actual_choice = jnp.where(is_inst, inst_t, attempted)
    outcome = jnp.where(congruent_t, actual_choice, 1 - actual_choice)
    reward_idx = jnp.where(use_twostep, outcome, actual_choice)
    reward = eff_payout[reward_idx]

    # Update baited rewards: clear chosen arm, then accumulate next trial draws.
    chosen_mask = jax.nn.one_hot(actual_choice, n_arms, dtype=jax_reward_dtype)
    cleared = baited * (jnp.asarray(1, dtype=jax_reward_dtype) - chosen_mask)
    next_baited = jnp.where(
        bait_t & (~pad_t), jnp.maximum(cleared, next_bait_draw), baited
    )

    out_choice = jnp.where(pad_t, jnp.int32(-1), actual_choice)
    out_reward = jnp.where(
        pad_t, jnp.asarray(-1, dtype=jax_reward_dtype), reward
    )
    out_inst = jnp.where(pad_t, False, is_inst)
    out_outcome = jnp.where(pad_t, jnp.int32(-1), outcome)
    return (
        out_choice,
        out_reward,
        out_inst,
        eff_payout,
        next_baited,
        out_outcome,
    )

  def _rollout_session(
      sess_key: chex.PRNGKey,
      sess_payouts: jax.Array,
      sess_inst: jax.Array,
      sess_pad: jax.Array,
      sess_bait: jax.Array,
      sess_bait_draws: jax.Array,
      sess_congruent: jax.Array,
      sess_obs: Mapping[str, jax.Array],
  ):
    trial_keys = jax.random.split(sess_key, n_trials)
    baited0 = jnp.where(
        use_baiting,
        sess_bait_draws[0],
        jnp.zeros((n_arms,), dtype=jax_reward_dtype),
    )

    # Trial 0: uniform random choice, agent_fun not called.
    prob0 = jnp.full((n_arms,), 1.0 / n_arms, dtype=jnp.float32)
    att0 = jax.random.randint(trial_keys[0], (), 0, n_arms, dtype=jnp.int32)
    next_draw_1 = sess_bait_draws[1] if n_trials > 1 else sess_bait_draws[0]
    c0, r0, i0, eff0, baited1, o0 = _apply_env_step(
        att0,
        sess_payouts[0],
        sess_inst[0],
        sess_pad[0],
        sess_bait[0],
        baited0,
        next_draw_1,
        sess_congruent[0],
    )
    if n_trials == 1:
      flat_s0 = (
          _flatten_state_jax(init_agent_state)
          if init_agent_state is not None
          else jnp.full((1,), jnp.nan, dtype=jnp.float32)
      )
      return (
          c0[None],
          r0[None],
          i0[None],
          prob0[None],
          flat_s0[None],
          eff0[None],
          o0[None],
      )

    # Trial 1: run outside scan to initialize agent_state when None.
    obs1 = {k: v[1] for k, v in sess_obs.items()}
    if use_twostep:
      obs1['outcome'] = o0
    logits1, state1 = agent_fun(
        params=agent_params,
        choice=c0,
        reward=r0,
        agent_state=init_agent_state,
        **obs1,
    )
    prob1 = jax.nn.softmax(logits1).astype(jnp.float32)
    att1 = jax.random.categorical(trial_keys[1], logits1).astype(jnp.int32)
    next_draw_2 = sess_bait_draws[2] if n_trials > 2 else sess_bait_draws[1]
    c1, r1, i1, eff1, baited2, o1 = _apply_env_step(
        att1,
        sess_payouts[1],
        sess_inst[1],
        sess_pad[1],
        sess_bait[1],
        baited1,
        next_draw_2,
        sess_congruent[1],
    )
    flat_state1 = _flatten_state_jax(state1)
    if init_agent_state is None:
      flat_state0 = jnp.full_like(flat_state1, jnp.nan)
    else:
      flat_state0 = _flatten_state_jax(init_agent_state)

    if n_trials == 2:
      return (
          jnp.stack([c0, c1]),
          jnp.stack([r0, r1]),
          jnp.stack([i0, i1]),
          jnp.stack([prob0, prob1]),
          jnp.stack([flat_state0, flat_state1]),
          jnp.stack([eff0, eff1]),
          jnp.stack([o0, o1]),
      )

    # Trials 2..n_trials - 1 via lax.scan.
    def _scan_body(carry, step_in):
      prev_state, prev_c, prev_r, prev_o, cur_baited = carry
      t_key, p_t, inst_t, pad_t, bait_t, next_draw, cong_t, obs_t = step_in
      call_obs = dict(obs_t)
      if use_twostep:
        call_obs['outcome'] = prev_o
      logits_t, new_state = agent_fun(
          params=agent_params,
          choice=prev_c,
          reward=prev_r,
          agent_state=prev_state,
          **call_obs,
      )
      prob_t = jax.nn.softmax(logits_t).astype(jnp.float32)
      att_t = jax.random.categorical(t_key, logits_t).astype(jnp.int32)
      c_t, r_t, i_t, eff_t, next_baited, o_t = _apply_env_step(
          att_t, p_t, inst_t, pad_t, bait_t, cur_baited, next_draw, cong_t
      )
      # Freeze state on padded trials so padding never corrupts carry.
      kept_state = jax.tree_util.tree_map(
          lambda old, new: jnp.where(pad_t, old, new), prev_state, new_state
      )
      kept_c = jnp.where(pad_t, prev_c, c_t)
      kept_r = jnp.where(pad_t, prev_r, r_t)
      kept_o = jnp.where(pad_t, prev_o, o_t)
      flat_s = _flatten_state_jax(kept_state)
      return (kept_state, kept_c, kept_r, kept_o, next_baited), (
          c_t,
          r_t,
          i_t,
          prob_t,
          flat_s,
          eff_t,
          o_t,
      )

    next_draws_rest = jnp.concatenate(
        [sess_bait_draws[3:], sess_bait_draws[-1:]], axis=0
    )
    obs_rest = {k: v[2:] for k, v in sess_obs.items()}
    _, (c_rest, r_rest, i_rest, prob_rest, state_rest, eff_rest, o_rest) = (
        jax.lax.scan(
            _scan_body,
            (state1, c1, r1, o1, baited2),
            (
                trial_keys[2:],
                sess_payouts[2:],
                sess_inst[2:],
                sess_pad[2:],
                sess_bait[2:],
                next_draws_rest,
                sess_congruent[2:],
                obs_rest,
            ),
        )
    )
    return (
        jnp.concatenate([jnp.stack([c0, c1]), c_rest], axis=0),
        jnp.concatenate([jnp.stack([r0, r1]), r_rest], axis=0),
        jnp.concatenate([jnp.stack([i0, i1]), i_rest], axis=0),
        jnp.concatenate([jnp.stack([prob0, prob1]), prob_rest], axis=0),
        jnp.concatenate(
            [jnp.stack([flat_state0, flat_state1]), state_rest], axis=0
        ),
        jnp.concatenate([jnp.stack([eff0, eff1]), eff_rest], axis=0),
        jnp.concatenate([jnp.stack([o0, o1]), o_rest], axis=0),
    )

  session_keys = jax.random.split(rng_key, n_sessions)
  vmapped = jax.jit(jax.vmap(_rollout_session))
  c_arr, r_arr, i_arr, prob_arr, state_arr, eff_arr, o_arr = vmapped(
      session_keys,
      payouts,
      inst_choice,
      padding,
      baiting,
      bait_draws,
      congruent,
      obs_for_agent,
  )

  all_choices = np.asarray(c_arr, dtype=int)
  reward_dtype = float if reward_is_float else int
  all_rewards = np.asarray(r_arr, dtype=reward_dtype)
  all_instructed = np.asarray(i_arr, dtype=bool)
  all_padding = pad_np.copy()

  choice_prob_np = np.array(prob_arr, dtype=np.float32, copy=True)
  agent_state_np = np.array(state_arr, dtype=np.float32, copy=True)
  choice_prob_np[all_padding] = neuro_dataset.PADDING_VALUES.get(
      'choice_prob', np.nan
  )
  agent_state_np[all_padding] = neuro_dataset.PADDING_VALUES.get(
      'agent_state', np.nan
  )

  stacked_features: dict[str, np.ndarray] = {
      'choice_prob': choice_prob_np,
      'agent_state': agent_state_np,
  }
  if reward_attr_name == 'payout':
    payout_out = np.array(eff_arr, dtype=payouts_np.dtype, copy=True)
    payout_out[all_padding] = neuro_dataset.PADDING_VALUES.get('payout', -1)
    stacked_features['payout'] = payout_out
  for k in obs_names:
    if use_twostep and k == 'outcome':
      obs_out = np.asarray(o_arr, dtype=int)
    else:
      obs_out = env_arrays.obs_raw[k].copy()
      obs_out[all_padding] = neuro_dataset.PADDING_VALUES.get(k, -1)
    stacked_features[k] = obs_out

  return all_choices, all_rewards, all_instructed, all_padding, stacked_features


def generate_synthetic_dataset(
    agent_fun: Callable[..., tuple[chex.Array, Any]] | None = None,
    agent_params: chex.ArrayTree | None = None,
    environment: PayoutMatrixObservationEnvironment | None = None,
    n_trials: int = 0,
    n_sessions: int = 0,
    rng_key: chex.PRNGKey | None = None,
    init_agent_state: Any = None,
    reward_attr_name: str | None = 'payout',
    scalars_to_add: np.ndarray | None = None,
    scalar_names_to_add: Sequence[str] | None = None,
    add_probs_and_state_to_scalars: bool = False,
    *,
    agentfun: Callable[..., tuple[chex.Array, Any]] | None = None,
    agent_signature: Sequence[types.ArgSpec] | None = None,
    task_type: types.TaskType | None = None,
) -> types.BehavioralChoiceDataset:
  """Generates a closed-loop synthetic `BehavioralChoiceDataset` rollout.

  Args:
    agent_fun: Choice prediction model callable accepting keyword arguments
      `params`, `choice`, `reward`, `agent_state`, and any environment
      observations (alias: `agentfun`).
    agent_params: Parameter vector or PyTree passed to `agent_fun`.
    environment: Closed-loop task environment.
    n_trials: Number of trials per session.
    n_sessions: Number of sessions to simulate.
    rng_key: JAX PRNGKey for stochastic action sampling.
    init_agent_state: Initial agent state at trial 0 (defaults to `None`).
    reward_attr_name: Environment attribute to record (e.g. `'payout'`), or
      `None` to skip.
    scalars_to_add: Optional array of scalars from the reference dataset (such
      as `reward_probs`) to include in the synthetic dataset.
    scalar_names_to_add: Names corresponding to the last dimension of
      `scalars_to_add`.
    add_probs_and_state_to_scalars: Whether to append simulated `choice_prob`
      and `agent_state` trajectories to `scalars`.
    agentfun: Alias for `agent_fun`.
    agent_signature: Optional sequence of `ArgSpec` configuring next-choice
      prediction inputs and targets on the returned `BehavioralChoiceDataset`.
    task_type: Task family to record on the returned BehavioralChoiceDataset.

  Returns:
    A synthetic `BehavioralChoiceDataset`.
  """
  resolved_agent_fun = agent_fun if agent_fun is not None else agentfun
  if resolved_agent_fun is None:
    raise ValueError('agent_fun (or agentfun) must be provided.')
  if environment is None or rng_key is None:
    raise ValueError('environment and rng_key must be provided.')

  env = copy.deepcopy(environment)
  n_arms = env.n_arms

  if scalars_to_add is not None:
    if scalar_names_to_add is None:
      raise ValueError(
          'scalars_to_add was provided without scalar_names_to_add.'
      )
    if scalars_to_add.shape[-1] != len(scalar_names_to_add):
      raise ValueError(
          'scalars_to_add last dimension must match len(scalar_names_to_add).'
      )
    scalars_to_add = np.asarray(scalars_to_add)[:n_sessions, :n_trials, :]

  scalar_feature_names = ['choice_prob', 'agent_state']
  if reward_attr_name is not None:
    scalar_feature_names.append(reward_attr_name)

  (
      all_choices,
      all_rewards,
      all_instructed,
      all_padding,
      stacked_features,
  ) = _rollout_payout_matrix_env_vectorized(
      agent_fun=resolved_agent_fun,
      agent_params=agent_params,
      env=env,
      n_sessions=n_sessions,
      n_trials=n_trials,
      rng_key=rng_key,
      init_agent_state=init_agent_state,
      reward_attr_name=reward_attr_name,
  )

  all_ignores = np.logical_or(all_padding, all_instructed)

  dataset_dict: dict[str, Any] = {
      'choice': np.asarray(all_choices, dtype=int),
      'reward': all_rewards,
      'instructed': np.asarray(all_instructed, dtype=bool),
      'padding': np.asarray(all_padding, dtype=bool),
      'ignore': all_ignores,
  }
  dataset_dict.update(stacked_features)

  if add_probs_and_state_to_scalars:
    all_scalars, scalar_names = convert_features_to_scalars(
        scalar_feature_names, stacked_features
    )
  else:
    all_scalars, scalar_names = None, None

  all_scalars, scalar_names = _merge_scalars(
      scalars_to_add, scalar_names_to_add, all_scalars, scalar_names
  )
  if all_scalars is not None and scalar_names is not None:
    dataset_dict['scalars'] = all_scalars
    dataset_dict['scalar_names'] = scalar_names

  if agent_signature is None:
    reward_dtype = (
        'float' if np.issubdtype(all_rewards.dtype, np.floating) else 'int'
    )
    valid_rewards = dataset_dict['reward'][~all_padding]
    if reward_dtype == 'int':
      reward_n_values: int | None = (
          max(2, int(np.max(valid_rewards)) + 1)
          if valid_rewards.size > 0
          else 2
      )
    else:
      reward_n_values = None
    derived_sig = [
        types.ArgSpec(
            name='choice', dtype='int', n_values=n_arms, should_shift=True
        ),
        types.ArgSpec(
            name='reward',
            dtype=reward_dtype,
            n_values=reward_n_values,
            should_shift=True,
        ),
    ]
    obs_shifts = getattr(env, '_observation_should_shift', {})
    for obs_name in env.observation_names:
      obs_arr = np.asarray(dataset_dict[obs_name])
      obs_dtype = (
          'float' if np.issubdtype(obs_arr.dtype, np.floating) else 'int'
      )
      if obs_dtype == 'int':
        valid_obs = obs_arr[obs_arr >= 0]
        obs_n_values: int | None = (
            max(2, int(np.max(valid_obs)) + 1)
            if valid_obs.size > 0
            else n_arms
        )
      else:
        obs_n_values = None
      derived_sig.append(
          types.ArgSpec(
              name=obs_name,
              dtype=obs_dtype,
              n_values=obs_n_values,
              should_shift=not bool(obs_shifts.get(obs_name, False)),
          )
      )
    resolved_signature: Sequence[types.ArgSpec] = tuple(derived_sig)
  else:
    resolved_signature = agent_signature

  return types.BehavioralChoiceDataset.from_dictionary(
      dataset_dict,
      agent_signature=resolved_signature,
      task_type=task_type,
  )


def generate_crossfold_validation_dataset(
    agentfun: Callable[..., tuple[chex.Array, chex.ArrayTree]],
    params_to_apply_to_dataset_1: chex.ArrayTree,
    params_to_apply_to_dataset_0: chex.ArrayTree,
    dataset0: _DatasetT,
    dataset1: _DatasetT,
    rng_key: chex.PRNGKey,
    environment_from_dataset_fn: Callable[
        [_DatasetT, int],
        Any,
    ],
    init_agent_state: chex.ArrayTree | None = None,
    add_probs_and_state_to_scalars: bool = False,
    include_original_scalars: bool = False,
) -> types.BehavioralChoiceDataset:
  """Generates a crossfold validation dataset from two dataset folds.

  If one fold has zero sessions (for example, splitting a single-session subject
  into even/odd folds), only the non-empty fold is simulated.

  Args:
    agentfun: Agent step function `(params, agent_state, **obs) -> (logits,
      new_state)`.
    params_to_apply_to_dataset_1: Agent parameters used to simulate `dataset1`.
    params_to_apply_to_dataset_0: Agent parameters used to simulate `dataset0`.
    dataset0: First fold of reference sessions.
    dataset1: Second fold of reference sessions.
    rng_key: JAX PRNG key for simulation.
    environment_from_dataset_fn: Callable `(dataset, rng_seed) -> environment`.
    init_agent_state: Optional initial agent state.
    add_probs_and_state_to_scalars: Whether to append choice probabilities and
      agent state to scalars.
    include_original_scalars: Whether to copy `scalars` and `scalar_names` from
      each reference fold.

  Returns:
    Simulated `BehavioralChoiceDataset` combining the non-empty fold(s).

  Raises:
    ValueError: If both `dataset0` and `dataset1` have zero sessions.
  """
  subkey0, subkey1 = jax.random.split(rng_key, 2)

  def _run_fold(ds, params, key):
    env = environment_from_dataset_fn(ds, 0)
    n_sessions, n_trials = ds.dictionary['reward'].shape
    scalars = ds.dictionary['scalars'] if include_original_scalars else None
    scalar_names = (
        ds.dictionary['scalar_names'] if include_original_scalars else None
    )
    return generate_synthetic_dataset(
        agent_fun=agentfun,
        agent_params=params,
        environment=env,
        n_trials=n_trials,
        n_sessions=n_sessions,
        rng_key=key,
        reward_attr_name='payout',
        init_agent_state=init_agent_state,
        add_probs_and_state_to_scalars=add_probs_and_state_to_scalars,
        scalars_to_add=scalars,
        scalar_names_to_add=scalar_names,
        agent_signature=getattr(ds, 'agent_signature', None),
        task_type=ds.task_type,
    )

  n_sessions_0 = dataset0.n_sessions
  n_sessions_1 = dataset1.n_sessions
  if n_sessions_0 == 0 and n_sessions_1 == 0:
    raise ValueError(
        'At least one fold must have positive n_sessions; got 0 for both.'
    )
  if n_sessions_1 == 0:
    return _run_fold(dataset0, params_to_apply_to_dataset_0, subkey1)
  if n_sessions_0 == 0:
    return _run_fold(dataset1, params_to_apply_to_dataset_1, subkey0)

  synth_dataset_1 = _run_fold(dataset1, params_to_apply_to_dataset_1, subkey0)
  synth_dataset_0 = _run_fold(dataset0, params_to_apply_to_dataset_0, subkey1)
  return dataset_utils.zipper_merge_datasets(synth_dataset_0, synth_dataset_1)


def simulate_dataset(
    dataset: neuro_dataset.NeuroDataset,
    agent_fun: Callable[..., tuple[chex.Array, Any]],
    agent_params: chex.ArrayTree,
    *,
    seed: int = 0,
    include_original_scalars: bool = True,
    add_probs_and_state_to_scalars: bool = False,
) -> types.BehavioralChoiceDataset:
  """Simulates a synthetic dataset matched to the sessions of `dataset`.

  Args:
    dataset: Reference dataset (`BehavioralChoiceDataset` or `NeuroDataset`)
      whose environment payouts, session lengths, and forced choices are used
      to drive the simulation.
    agent_fun: Choice prediction model callable.
    agent_params: Fitted parameter vector or PyTree for `agent_fun`.
    seed: Random seed for both environment payout sampling and agent rollouts.
    include_original_scalars: Whether to copy `scalars` and `scalar_names` from
      `dataset` into the returned synthetic dataset.
    add_probs_and_state_to_scalars: Whether to append simulated choice
      probabilities and agent states to `scalars`.

  Returns:
    A simulated `BehavioralChoiceDataset` with the same shape as `dataset`.
  """
  env = environment_from_dataset(dataset, rng_seed=seed)
  n_sessions, n_trials = dataset.dictionary['choice'].shape
  scalars_to_add = None
  scalar_names_to_add = None
  if (
      include_original_scalars
      and 'scalars' in dataset.dictionary
      and 'scalar_names' in dataset.dictionary
  ):
    scalars_to_add = np.asarray(dataset.dictionary['scalars'])
    scalar_names_to_add = [str(s) for s in dataset.dictionary['scalar_names']]

  synth = generate_synthetic_dataset(
      agent_fun=agent_fun,
      agent_params=agent_params,
      environment=env,
      n_trials=n_trials,
      n_sessions=n_sessions,
      rng_key=jax.random.PRNGKey(seed),
      scalars_to_add=scalars_to_add,
      scalar_names_to_add=scalar_names_to_add,
      add_probs_and_state_to_scalars=add_probs_and_state_to_scalars,
      agent_signature=getattr(dataset, 'agent_signature', None),
      task_type=dataset.task_type,
  )
  synth.has_subject_index = bool(dataset.has_subject_index)
  for extra_key in ('congruent', 'baiting', 'subject_id'):
    if extra_key in dataset.dictionary and extra_key not in synth.dictionary:
      synth.dictionary[extra_key] = np.asarray(
          dataset.dictionary[extra_key]
      ).copy()
  return synth
