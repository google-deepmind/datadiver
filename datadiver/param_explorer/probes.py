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

"""Synthetic probe regimes for the parameter explorer.

Probe sessions are handcrafted input sequences that drive a program through a
known behavioral pattern, so that its state dynamics can be read off directly
rather than inferred from a real subject's behavior.
"""

from typing import Any
import numpy as np


def create_two_armed_bandit_probe_sessions(
    n_trials: int = 200,
) -> dict[str, dict[str, Any]]:
  """Creates standard two-armed bandit probe sessions."""
  half = n_trials // 2
  rest = n_trials - half
  return {
      'Left Rewards, then Right Rewards': {
          'choice': np.array([0] * half + [1] * rest, dtype=int),
          'reward': np.ones(n_trials, dtype=int),
      },
      'Left Rewards, then Left Unrewards': {
          'choice': np.zeros(n_trials, dtype=int),
          'reward': np.array([1] * half + [0] * rest, dtype=int),
      },
      'Left Unrewards, then Right Unrewards': {
          'choice': np.array([0] * half + [1] * rest, dtype=int),
          'reward': np.zeros(n_trials, dtype=int),
      },
      'Alternate Left/Right Rewards': {
          'choice': np.resize([0, 1], n_trials).astype(int),
          'reward': np.ones(n_trials, dtype=int),
      },
      'Alternate Left/Right Unrewards': {
          'choice': np.resize([0, 1], n_trials).astype(int),
          'reward': np.zeros(n_trials, dtype=int),
      },
      'All Lefts, Alternate Reward/Unreward': {
          'choice': np.zeros(n_trials, dtype=int),
          'reward': np.resize([1, 0], n_trials).astype(int),
      },
  }


def create_novelty_bandit_probe_sessions(
    n_trials: int = 200,
) -> dict[str, dict[str, Any]]:
  """Creates three-armed novelty-bandit probe sessions."""
  half = n_trials // 2
  rest = n_trials - half
  third = n_trials // 3
  no_novel = np.full(n_trials, -1, dtype=int)

  block_choices = np.array(
      [0] * third + [1] * third + [2] * (n_trials - 2 * third), dtype=int
  )
  cycle_choices = np.arange(n_trials, dtype=int) % 3
  cycle_choices_10 = (np.arange(n_trials, dtype=int) // 10) % 3
  all_opt0 = np.zeros(n_trials, dtype=int)
  all_rewards = np.ones(n_trials, dtype=int)
  all_unrewards = np.zeros(n_trials, dtype=int)

  novel_at_half = np.full(n_trials, -1, dtype=int)
  if half < n_trials:
    novel_at_half[half] = 2
  choose_novel_at_half = np.array([0] * half + [2] * rest, dtype=int)

  repeated_novel = np.full(n_trials, -1, dtype=int)
  for step_i, trial_t in enumerate(range(0, n_trials, 40)):
    repeated_novel[trial_t] = step_i % 3

  return {
      'No Novelty: Options 0, 1, 2 in Thirds (All Rewards)': {
          'choice': block_choices.copy(),
          'reward': all_rewards.copy(),
          'novel_option': no_novel.copy(),
      },
      'No Novelty: Options 0, 1, 2 in Thirds (All Unrewards)': {
          'choice': block_choices.copy(),
          'reward': all_unrewards.copy(),
          'novel_option': no_novel.copy(),
      },
      'No Novelty: All Option 0, Rewards then Unrewards': {
          'choice': all_opt0.copy(),
          'reward': np.array([1] * half + [0] * rest, dtype=int),
          'novel_option': no_novel.copy(),
      },
      'No Novelty: All Option 0, Alternate Reward/Unreward': {
          'choice': all_opt0.copy(),
          'reward': np.resize([1, 0], n_trials).astype(int),
          'novel_option': no_novel.copy(),
      },
      'No Novelty: Cycle Options 0/1/2 in Runs of 10 (All Rewards)': {
          'choice': cycle_choices_10.copy(),
          'reward': all_rewards.copy(),
          'novel_option': no_novel.copy(),
      },
      'No Novelty: Cycle Options 0/1/2 in Runs of 10 (All Unrewards)': {
          'choice': cycle_choices_10.copy(),
          'reward': all_unrewards.copy(),
          'novel_option': no_novel.copy(),
      },
      'Novel Option Halfway (Chosen, All Rewards)': {
          'choice': choose_novel_at_half.copy(),
          'reward': all_rewards.copy(),
          'novel_option': novel_at_half.copy(),
      },
      'Novel Option Halfway (Chosen, All Unrewards)': {
          'choice': choose_novel_at_half.copy(),
          'reward': all_unrewards.copy(),
          'novel_option': novel_at_half.copy(),
      },
      'Cycling Novel Options Every 40 Trials (All Rewards)': {
          'choice': cycle_choices.copy(),
          'reward': all_rewards.copy(),
          'novel_option': repeated_novel.copy(),
      },
      'Cycling Novel Options Every 40 Trials (All Unrewards)': {
          'choice': cycle_choices.copy(),
          'reward': all_unrewards.copy(),
          'novel_option': repeated_novel.copy(),
      },
  }


def create_twostep_probe_sessions(
    n_trials: int = 200,
) -> dict[str, dict[str, Any]]:
  """Creates two-step task probe sessions."""
  half = n_trials // 2
  rest = n_trials - half
  choice_half_l_half_r = np.array([0] * half + [1] * rest, dtype=int)
  common_80_20 = np.concatenate([
      np.resize([1, 1, 1, 1, 0], half),
      np.resize([1, 1, 1, 1, 0], rest),
  ])
  outcome_80_20 = np.where(
      common_80_20 == 1, choice_half_l_half_r, 1 - choice_half_l_half_r
  )
  reward_switched = np.concatenate([
      (outcome_80_20[:half] == 0).astype(float),
      (outcome_80_20[half:] == 1).astype(float),
  ])
  outcome_all_left_80_20 = np.where(common_80_20 == 1, 0, 1)
  reward_all_left_switched = np.concatenate([
      (outcome_all_left_80_20[:half] == 0).astype(float),
      (outcome_all_left_80_20[half:] == 1).astype(float),
  ])
  return {
      (
          f'{half} Common Left (c=0, o=0) Rewards, then {rest} Common Right'
          ' (c=1, o=1) Rewards'
      ): {
          'choice': np.array([0] * half + [1] * rest, dtype=int),
          'outcome': np.array([0] * half + [1] * rest, dtype=int),
          'reward': np.ones(n_trials, dtype=float),
      },
      (
          f'{half} Choose Left then {rest} Choose Right, 80/20 Transitions'
          ' (Left then Right Rewarded)'
      ): {
          'choice': choice_half_l_half_r,
          'outcome': outcome_80_20,
          'reward': reward_switched,
      },
      'All Choose Left, 80/20 Transitions (Left then Right Rewarded)': {
          'choice': np.zeros(n_trials, dtype=int),
          'outcome': outcome_all_left_80_20,
          'reward': reward_all_left_switched,
      },
      'All Choose Left, Rare Right Outcome (c=0, o=1) Rewarded': {
          'choice': np.zeros(n_trials, dtype=int),
          'outcome': np.ones(n_trials, dtype=int),
          'reward': np.ones(n_trials, dtype=float),
      },
      (
          f'{half} Common Left (c=0, o=0) Rewards, then {rest} Rare Right'
          ' (c=0, o=1) Rewards'
      ): {
          'choice': np.zeros(n_trials, dtype=int),
          'outcome': np.array([0] * half + [1] * rest, dtype=int),
          'reward': np.ones(n_trials, dtype=float),
      },
      (
          f'{half} Common Left (c=0, o=0) Rewards, then {rest} Common Left'
          ' Omissions'
      ): {
          'choice': np.zeros(n_trials, dtype=int),
          'outcome': np.zeros(n_trials, dtype=int),
          'reward': np.array([1.0] * half + [0.0] * rest, dtype=float),
      },
      'Alternate Common Left/Right, All Rewarded': {
          'choice': np.resize([0, 1], n_trials).astype(int),
          'outcome': np.resize([0, 1], n_trials).astype(int),
          'reward': np.ones(n_trials, dtype=float),
      },
      'All Choose Left, Alternate Outcome 0 (Omission) / Outcome 1 (Reward)': {
          'choice': np.zeros(n_trials, dtype=int),
          'outcome': np.resize([0, 1], n_trials).astype(int),
          'reward': np.resize([0.0, 1.0], n_trials).astype(float),
      },
  }


def create_probe_sessions_for_task(
    task_type: str,
    n_trials: int = 200,
) -> dict[str, dict[str, Any]]:
  """Creates default synthetic probe sessions for `task_type`."""
  match task_type:
    case 'two_armed_bandit':
      return create_two_armed_bandit_probe_sessions(n_trials=n_trials)
    case 'novelty_bandit':
      return create_novelty_bandit_probe_sessions(n_trials=n_trials)
    case 'twostep':
      return create_twostep_probe_sessions(n_trials=n_trials)
    case _:
      raise ValueError(
          f'Unknown task_type {task_type!r}; expected one of '
          "('two_armed_bandit', 'novelty_bandit', 'twostep')."
      )
