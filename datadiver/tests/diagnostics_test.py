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

from absl.testing import absltest
from absl.testing import parameterized
from datadiver.library import diagnostics
from datadiver.library import neuro_dataset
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
    ds = neuro_dataset.BehavioralChoiceDataset.from_dictionary(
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

    raw_neuro_ds = neuro_dataset.NeuroDataset(
        data_dict, task_type='two_armed_bandit'
    )
    self.assertIsNotNone(diagnostics.plot_session(raw_neuro_ds, sess_i=0))
    _, ax_raw_bout = plt.subplots()
    diagnostics.plot_bout_lengths(raw_neuro_ds, ax=ax_raw_bout)
    _, ax_raw_reg = plt.subplots()
    raw_coefs = diagnostics.plot_trial_history_regression(
        raw_neuro_ds, n_trials_back=3, ax=ax_raw_reg
    )
    self.assertLen(raw_coefs['choice'], 3)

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

  def test_conditional_logit_recovers_known_preferences(self):
    # Generate 3-arm bandit trials where the agent strongly repeats rewarded
    # choices and seeks novel options, plus padded trailing trials.
    rng = np.random.default_rng(7)
    n_sessions, n_trials = 10, 80
    choices = np.zeros((n_sessions, n_trials), dtype=int)
    rewards = rng.integers(0, 2, size=(n_sessions, n_trials))
    novel = np.full((n_sessions, n_trials), -1, dtype=int)
    for s in range(n_sessions):
      for t in range(1, n_trials):
        if rng.random() < 0.15:
          novel[s, t] = int(rng.integers(0, 3))
        logits = np.zeros(3)
        logits[choices[s, t - 1]] += 0.6 + (1.2 if rewards[s, t - 1] else -1.2)
        if novel[s, t] >= 0:
          logits[novel[s, t]] += 1.5
        probs = np.exp(logits - np.max(logits))
        probs /= probs.sum()
        choices[s, t] = int(rng.choice(3, p=probs))
    padding = np.zeros((n_sessions, n_trials), dtype=bool)
    padding[:, -5:] = True
    choices[padding] = -1
    rewards[padding] = -1

    coefs = diagnostics.get_conditional_logit_lagged_regression_coefs(
        {
            'choice': choices,
            'reward': rewards,
            'novel_option': novel,
            'padding': padding,
            'ignore': padding.copy(),
        },
        n_trials_back=2,
        n_choices=3,
        use_novel_option=True,
    )
    self.assertGreater(coefs['choice'][0], 0.3)
    self.assertGreater(coefs['reward'][0], 0.8)
    self.assertGreater(coefs['novel_option'][0], 1.0)
    self.assertLess(abs(coefs['choice'][1]), 0.35)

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

  def test_single_to_multisubject_preserves_1d_subject_id(self):
    subject0 = neuro_dataset.NeuroDataset({
        'choice': np.array([[0, 1, 0], [1, 0, 1]], dtype=int),
        'reward': np.array([[1, 0, 1], [0, 1, 0]], dtype=int),
        'subject_id': np.array([0, 0], dtype=int),
    })
    subject1 = neuro_dataset.NeuroDataset({
        'choice': np.array([[1, 1, 0, 0, 1]], dtype=int),
        'reward': np.array([[0, 1, 1, 0, 1]], dtype=int),
        'subject_id': np.array([1], dtype=int),
    })
    merged_dict = diagnostics.single_to_multisubject([subject0, subject1])
    merged_choices = np.asarray(merged_dict['choice'])
    self.assertEqual(merged_choices.shape, (3, 5))
    np.testing.assert_array_equal(merged_dict['subject_id'], [0, 0, 1])
    np.testing.assert_array_equal(merged_choices[:2, 3:], -1)

  def test_plot_session_scalars_to_plot(self):
    scalar_names = [
        'choice_prob_0',
        'choice_prob_1',
        'agent_state_0',
        'agent_state_1',
        'payout_0',
        'payout_1',
    ]
    data_dict = {
        'choice': np.array([[0, 1, 0, 1, 1]], dtype=int),
        'reward': np.array([[1, 0, 1, 1, 0]], dtype=int),
        'scalars': np.linspace(0.1, 0.9, 5 * 6).reshape(1, 5, 6),
        'scalar_names': scalar_names,
    }
    for preset, expected in [
        ('latents', ['agent_state_0', 'agent_state_1']),
        ('choice_probs', ['choice_prob_0', 'choice_prob_1']),
        ('payouts', ['payout_0', 'payout_1']),
        (['agent_state_1', 'payout_0'], ['agent_state_1', 'payout_0']),
    ]:
      fig, ax = plt.subplots()
      diagnostics.plot_session(
          data_dict,
          task_type='two_armed_bandit',
          ax=ax,
          scalars_to_plot=preset,
          show_legend=True,
      )
      legend_labels = [t.get_text() for t in ax.get_legend().get_texts()]
      self.assertEqual(legend_labels, expected)
      plt.close(fig)

    with self.assertRaisesRegex(ValueError, 'Unknown scalars_to_plot'):
      diagnostics.plot_session(
          data_dict,
          task_type='two_armed_bandit',
          scalars_to_plot='invalid',  # pyrefly: ignore[bad-argument-type]
      )
    with self.assertRaisesRegex(ValueError, 'not found'):
      diagnostics.plot_session(
          data_dict,
          task_type='two_armed_bandit',
          scalars_to_plot=['missing_trace'],
      )

  def test_plot_session_twostep_scalars_to_plot(self):
    twostep_dict = {
        'choice': np.array([[0, 1, 0, 1, 1]], dtype=int),
        'reward': np.array([[1, 0, 1, 1, 0]], dtype=int),
        'outcome': np.array([[0, 1, 0, 1, 0]], dtype=int),
        'scalars': np.linspace(0.1, 0.9, 5 * 4).reshape(1, 5, 4),
        'scalar_names': [
            'trans_common',
            'reward_prob0',
            'reward_prob1',
            'agent_state_0',
        ],
    }
    for preset, expected in [
        ('payouts', ['reward_prob0', 'reward_prob1']),
        (['agent_state_0', 'reward_prob0'], ['agent_state_0', 'reward_prob0']),
    ]:
      fig, ax = plt.subplots()
      diagnostics.plot_session(
          twostep_dict,
          task_type='twostep',
          ax=ax,
          scalars_to_plot=preset,
          show_legend=True,
      )
      legend_labels = [t.get_text() for t in ax.get_legend().get_texts()]
      self.assertEqual(legend_labels, expected)
      plt.close(fig)


if __name__ == '__main__':
  absltest.main()
