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

from absl.testing import absltest
from absl.testing import parameterized
from datadiver.library import dataset_utils
from datadiver.library import diagnostics
import matplotlib.pyplot as plt
import numpy as np


class DiagnosticsTest(parameterized.TestCase):

  def tearDown(self):
    plt.close('all')
    super().tearDown()

  def test_two_armed_bandit_session_bout_and_logistic_regression(self):
    rng = np.random.RandomState(0)
    n_sessions, n_trials = 6, 40
    choices = rng.randint(0, 2, size=(n_sessions, n_trials))
    rewards = rng.randint(0, 2, size=(n_sessions, n_trials))
    padding = np.zeros((n_sessions, n_trials), dtype=bool)
    padding[0, -5:] = True
    choices[0, -5:] = -1
    rewards[0, -5:] = -1
    data_dict = {
        'choice': choices,
        'reward': rewards,
        'padding': padding,
        'ignore': padding.copy(),
        'scalars': rng.uniform(0.2, 0.8, size=(n_sessions, n_trials, 2)),
        'scalar_names': ['reward_probs0', 'reward_probs1'],
    }
    ds = dataset_utils.dataset_from_dictionary(
        data_dict, task_type='two_armed_bandit'
    )

    ax_sess = diagnostics.plot_session(ds, sess_i=0)
    self.assertIsNotNone(ax_sess)

    _, ax_bout = plt.subplots()
    diagnostics.plot_bout_lengths(ds, ax=ax_bout, dist_type='cumulative')
    self.assertNotEmpty(ax_bout.lines)

    _, ax_reg = plt.subplots()
    coefs = diagnostics.plot_trial_history_regression(
        ds, n_trials_back=3, ax=ax_reg
    )
    self.assertIn('choice', coefs)
    self.assertIn('reward', coefs)
    self.assertLen(coefs['choice'], 3)
    self.assertLen(coefs['reward'], 3)

  def test_novelty_bandit_session_and_conditional_logit_regression(self):
    rng = np.random.RandomState(1)
    n_sessions, n_trials = 6, 45
    choices = rng.randint(0, 3, size=(n_sessions, n_trials))
    rewards = rng.randint(0, 2, size=(n_sessions, n_trials))
    novel_option = rng.choice(
        [-1, 0, 1, 2], size=(n_sessions, n_trials), p=[0.7, 0.1, 0.1, 0.1]
    )
    padding = np.zeros((n_sessions, n_trials), dtype=bool)
    data_dict = {
        'choice': choices,
        'reward': rewards,
        'novel_option': novel_option,
        'padding': padding,
        'ignore': padding.copy(),
        'scalars': rng.uniform(0.2, 0.8, size=(n_sessions, n_trials, 3)),
        'scalar_names': [
            'reward_probs_option_0',
            'reward_probs_option_1',
            'reward_probs_option_2',
        ],
    }
    ax_sess = diagnostics.plot_session(
        data_dict, sess_i=0, task_type='novelty_bandit'
    )
    self.assertIsNotNone(ax_sess)

    _, ax_reg = plt.subplots()
    coefs = diagnostics.plot_trial_history_regression(
        data_dict, n_trials_back=2, task_type='novelty_bandit', ax=ax_reg
    )
    self.assertIn('choice', coefs)
    self.assertIn('reward', coefs)
    self.assertIn('novel_option', coefs)
    self.assertLen(coefs['choice'], 2)
    self.assertLen(coefs['novel_option'], 3)  # lags 0, 1, 2

  def test_twostep_session_and_regression(self):
    rng = np.random.RandomState(2)
    n_sessions, n_trials = 8, 50
    choices = rng.randint(0, 2, size=(n_sessions, n_trials))
    congruent = rng.binomial(1, 0.75, size=(n_sessions, n_trials)).astype(bool)
    outcomes = np.where(congruent, choices, 1 - choices)
    rewards = rng.randint(0, 2, size=(n_sessions, n_trials))
    padding = np.zeros((n_sessions, n_trials), dtype=bool)
    scalars = np.stack(
        [
            congruent.astype(float),
            np.full((n_sessions, n_trials), 0.8),
            np.full((n_sessions, n_trials), 0.2),
        ],
        axis=-1,
    )
    data_dict = {
        'choice': choices,
        'reward': rewards,
        'outcome': outcomes,
        'congruent': congruent,
        'padding': padding,
        'ignore': padding.copy(),
        'scalars': scalars,
        'scalar_names': ['trans_common', 'reward_prob0', 'reward_prob1'],
    }
    ax_sess = diagnostics.plot_session(
        data_dict, sess_i=0, task_type='twostep'
    )
    self.assertIsNotNone(ax_sess)

    _, ax_reg = plt.subplots()
    coefs = diagnostics.plot_trial_history_regression(
        data_dict, n_trials_back=2, task_type='twostep', ax=ax_reg
    )
    for key in ('cr', 'co', 'ur', 'uo'):
      self.assertIn(key, coefs)
      self.assertLen(coefs[key], 2)

  @parameterized.parameters(
      diagnostics.plot_session, diagnostics.plot_trial_history_regression
  )
  def test_dispatchers_reject_unknown_task_type(self, dispatcher):
    data_dict = {'choice': np.zeros((1, 5), dtype=int)}
    with self.assertRaisesRegex(ValueError, "got 'two_step'"):
      dispatcher(data_dict, task_type='two_step')  # pyrefly: ignore[bad-argument-type]

  @parameterized.parameters(
      diagnostics.plot_session, diagnostics.plot_trial_history_regression
  )
  def test_dispatchers_require_task_type(self, dispatcher):
    data_dict = {'choice': np.zeros((1, 5), dtype=int)}
    with self.assertRaisesRegex(ValueError, 'got None'):
      dispatcher(data_dict)


if __name__ == '__main__':
  absltest.main()
