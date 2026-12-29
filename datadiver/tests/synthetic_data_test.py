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
from datadiver.library import neuro_dataset
from datadiver.library import synthetic_data
from datadiver.library import types
import jax
import jax.numpy as jnp
import numpy as np


def _two_armed_agent(*, choice, reward, params, agent_state, **unused_kwargs):
  del unused_kwargs
  if agent_state is None:
    agent_state = jnp.zeros((2,))
  updated = agent_state.at[choice].set(
      agent_state[choice] + params[0] * (reward - agent_state[choice])
  )
  logits = params[1] * updated
  return logits, updated


def _novelty_agent(
    *, choice, reward, novel_option, params, agent_state, **unused_kwargs
):
  del choice, reward, unused_kwargs
  if agent_state is None:
    agent_state = jnp.zeros((3,))
  logits = agent_state.at[2].add(params[0] * novel_option)
  return logits, agent_state


def _twostep_agent(
    *, choice, reward, outcome, params, agent_state, **unused_kwargs
):
  del choice, unused_kwargs
  if agent_state is None:
    agent_state = jnp.zeros((2,))
  updated = agent_state.at[outcome].add(params[0] * (2 * reward - 1))
  return updated, updated


class SyntheticDataTest(parameterized.TestCase):

  def test_simulate_two_armed_bandit_with_baiting_and_instructed(self):
    dictionary = {
        'choice': np.array([[0, 1, 0, -1], [1, 1, 0, 1]], dtype=int),
        'reward': np.array([[1, 0, 1, -1], [0, 1, 0, 1]], dtype=int),
        'padding': np.array(
            [[False, False, False, True], [False, False, False, False]]
        ),
        'ignore': np.array(
            [[False, True, False, True], [False, False, False, False]]
        ),
        'instructed': np.array(
            [[False, True, False, False], [False, False, False, False]]
        ),
        'baiting': np.ones((2, 4), dtype=bool),
        'scalars': np.full((2, 4, 2), 0.5, dtype=np.float32),
        'scalar_names': ['reward_probs0', 'reward_probs1'],
    }
    sig = (
        types.ArgSpec('choice', 'int', 2, should_shift=True),
        types.ArgSpec('reward', 'int', 2, should_shift=True),
    )
    real_ds = types.BehavioralChoiceDataset.from_dictionary(
        dictionary, agent_signature=sig, task_type='two_armed_bandit'
    )
    synth_ds = synthetic_data.simulate_dataset(
        real_ds,
        _two_armed_agent,
        jnp.array([0.3, 2.0]),
        seed=42,
        add_probs_and_state_to_scalars=True,
    )
    self.assertEqual(synth_ds.dictionary['choice'].shape, (2, 4))
    # Trial 3 of session 0 is padded (-1).
    self.assertEqual(synth_ds.dictionary['choice'][0, 3], -1)
    # Trial 1 of session 0 was instructed to choose arm 1.
    self.assertEqual(synth_ds.dictionary['choice'][0, 1], 1)
    self.assertTrue(synth_ds.dictionary['instructed'][0, 1])
    self.assertEqual(synth_ds.n_sessions, 2)
    self.assertEqual(synth_ds.n_trials, 4)

  def test_simulate_novelty_bandit(self):
    sig = (
        types.ArgSpec('choice', 'int', 3, should_shift=True),
        types.ArgSpec('reward', 'int', 2, should_shift=True),
        types.ArgSpec('novel_option', 'int', 2, should_shift=False),
    )
    dictionary = {
        'choice': np.array([[0, 2, 1, 2]], dtype=int),
        'reward': np.array([[1, 1, 0, 1]], dtype=int),
        'novel_option': np.array([[0, 1, 0, 1]], dtype=int),
        'ignore': np.zeros((1, 4), dtype=bool),
        'padding': np.zeros((1, 4), dtype=bool),
        'scalars': np.full((1, 4, 3), 0.4, dtype=np.float32),
        'scalar_names': ['reward_probs0', 'reward_probs1', 'reward_probs2'],
    }
    real_ds = types.BehavioralChoiceDataset.from_dictionary(
        dictionary, agent_signature=sig, task_type='novelty_bandit'
    )
    synth_ds = synthetic_data.simulate_dataset(
        real_ds,
        _novelty_agent,
        jnp.array([1.5]),
        seed=7,
    )
    self.assertEqual(synth_ds.dictionary['choice'].shape, (1, 4))
    np.testing.assert_array_equal(
        synth_ds.dictionary['novel_option'], dictionary['novel_option']
    )

  def test_simulate_twostep(self):
    sig = (
        types.ArgSpec('choice', 'int', 2, should_shift=True),
        types.ArgSpec('reward', 'int', 2, should_shift=True),
        types.ArgSpec('outcome', 'int', 2, should_shift=True),
    )
    dictionary = {
        'choice': np.array([[0, 1, 0, 1]], dtype=int),
        'reward': np.array([[1, 0, 1, 0]], dtype=int),
        'outcome': np.array([[0, 0, 0, 1]], dtype=int),
        'congruent': np.array([[True, False, True, True]], dtype=bool),
        'ignore': np.zeros((1, 4), dtype=bool),
        'padding': np.zeros((1, 4), dtype=bool),
        'scalars': np.full((1, 4, 2), 0.6, dtype=np.float32),
        'scalar_names': ['reward_probs0', 'reward_probs1'],
    }
    real_ds = types.BehavioralChoiceDataset.from_dictionary(
        dictionary, agent_signature=sig, task_type='twostep'
    )
    synth_ds = synthetic_data.simulate_dataset(
        real_ds,
        _twostep_agent,
        jnp.array([0.8]),
        seed=11,
    )
    self.assertIn('outcome', synth_ds.dictionary)
    # Outcome equals choice if congruent, else 1 - choice.
    choices = synth_ds.dictionary['choice'][0]
    outcomes = synth_ds.dictionary['outcome'][0]
    self.assertEqual(outcomes[0], choices[0])
    self.assertEqual(outcomes[1], 1 - choices[1])
    self.assertEqual(outcomes[2], choices[2])
    self.assertEqual(outcomes[3], choices[3])

    padded_dictionary = {
        'choice': np.array([[0, 1, -1]], dtype=int),
        'reward': np.array([[1, 0, -1]], dtype=int),
        'outcome': np.array([[0, 0, -1]], dtype=int),
        'congruent': np.array([[True, False, True]], dtype=bool),
        'ignore': np.array([[False, False, True]], dtype=bool),
        'padding': np.array([[False, False, True]], dtype=bool),
    }
    padded_real_ds = types.BehavioralChoiceDataset.from_dictionary(
        padded_dictionary, agent_signature=sig, task_type='twostep'
    )
    padded_synth_ds = synthetic_data.simulate_dataset(
        padded_real_ds, _twostep_agent, jnp.array([0.8]), seed=11
    )
    padded_choices = padded_synth_ds.dictionary['choice'][0]
    padded_outcomes = padded_synth_ds.dictionary['outcome'][0]
    self.assertEqual(padded_outcomes[0], padded_choices[0])
    self.assertEqual(padded_outcomes[1], 1 - padded_choices[1])
    self.assertEqual(padded_outcomes[2], -1)

  def test_simulate_dataset_preserves_continuous_float_rewards(self):
    float_ds = neuro_dataset.NeuroDataset(
        dictionary={
            'choice': np.array([[0, 1, 0]], dtype=int),
            'reward': np.array([[0.25, 0.75, 0.5]], dtype=float),
            'instructed': np.ones((1, 3), dtype=bool),
        },
        task_type='two_armed_bandit',
    )
    synth_ds = synthetic_data.simulate_dataset(
        float_ds, _two_armed_agent, jnp.array([0.3, 2.0]), seed=3
    )
    self.assertTrue(
        np.issubdtype(synth_ds.dictionary['reward'].dtype, np.floating)
    )
    np.testing.assert_allclose(
        synth_ds.dictionary['reward'], np.array([[0.25, 0.75, 0.5]])
    )

  def test_environment_from_raw_neuro_dataset_infers_n_arms(self):
    raw_dict = {
        'choice': np.array([[0, 1, 0, 1], [1, 2, 0, 1]], dtype=int),
        'reward': np.array([[1, 0, 1, 0], [0, 1, 1, 0]], dtype=int),
    }
    raw_ds = neuro_dataset.NeuroDataset(raw_dict)
    self.assertFalse(hasattr(raw_ds, 'n_arms'))
    env = synthetic_data.environment_from_dataset(raw_ds, rng_seed=42)
    self.assertEqual(env.n_arms, 3)
    self.assertEqual(env.n_sessions, 2)
    self.assertEqual(env.n_trials, 4)

  def test_environment_from_raw_neuro_dataset_infers_n_arms_clamps_to_at_least_two(
      self,
  ):
    # When all choices are 0, n_arms must clamp to at least 2.
    raw_dict = {
        'choice': np.array([[0, 0, 0, 0]], dtype=int),
        'reward': np.array([[1, 0, 1, 0]], dtype=int),
    }
    raw_ds = neuro_dataset.NeuroDataset(raw_dict)
    env = synthetic_data.environment_from_dataset(raw_ds, rng_seed=42)
    self.assertEqual(env.n_arms, 2)

  def test_environment_from_dataset_empirical_reward_fallback(self):
    ds_with_reward = neuro_dataset.NeuroDataset({
        'choice': np.array([[0, 1]], dtype=int),
        'reward': np.array([[1, 1]], dtype=int),
    })
    env_with_reward = synthetic_data.environment_from_dataset(
        ds_with_reward, rng_seed=0
    )
    env_with_reward.new_session()
    _, trial0_unchosen_reward, _ = env_with_reward.step(1)
    self.assertEqual(trial0_unchosen_reward, 1)

    ds_without_reward = neuro_dataset.NeuroDataset({
        'choice': np.array([[0, 1]], dtype=int),
    })
    env_without_reward = synthetic_data.environment_from_dataset(
        ds_without_reward, rng_seed=0
    )
    env_without_reward.new_session()
    _, trial0_zero_reward, _ = env_without_reward.step(1)
    self.assertEqual(trial0_zero_reward, 0)

  def test_simulate_dataset_preserves_has_subject_index(self):
    raw_ds = neuro_dataset.NeuroDataset(
        dictionary={
            'choice': np.array([[0, 1, 0], [1, 0, 1]], dtype=int),
            'reward': np.array([[1, 0, 1], [0, 1, 0]], dtype=int),
        },
        has_subject_index=True,
    )
    synth_ds = synthetic_data.simulate_dataset(
        raw_ds, _two_armed_agent, jnp.array([0.3, 2.0]), seed=5
    )
    self.assertTrue(synth_ds.has_subject_index)

  def test_novelty_bandit_n_arms_and_signature_inference_from_raw_dataset(self):
    raw_novelty = neuro_dataset.NeuroDataset(
        dictionary={
            'choice': np.array([[0, 0, 0, 0]], dtype=int),
            'reward': np.array([[0.5, 0.0, 1.0, 0.25]], dtype=float),
            'novel_option': np.array([[0, 1, -1, 2]], dtype=int),
        },
        task_type='novelty_bandit',
    )
    env = synthetic_data.environment_from_dataset(raw_novelty, rng_seed=0)
    self.assertEqual(env.n_arms, 3)

    padded_novelty = neuro_dataset.NeuroDataset(
        dictionary={
            'choice': np.array([[-1, -1]], dtype=int),
            'reward': np.array([[-1.0, -1.0]], dtype=float),
        },
        task_type='novelty_bandit',
    )
    padded_env = synthetic_data.environment_from_dataset(
        padded_novelty, rng_seed=0
    )
    self.assertEqual(padded_env.n_arms, 3)

    # Simulate from plain NeuroDataset with float payouts and novel_option.
    float_env = synthetic_data.PayoutMatrixObservationEnvironment(
        payouts=np.full((1, 4, 3), 0.5, dtype=float),
        observation={'novel_option': np.array([[0, 1, -1, 2]], dtype=int)},
        observation_should_shift={'novel_option': True},
    )
    synth_novel = synthetic_data.generate_synthetic_dataset(
        agent_fun=_novelty_agent,
        agent_params=jnp.array([1.0]),
        environment=float_env,
        n_trials=4,
        n_sessions=1,
        rng_key=jnp.array([0, 7], dtype=jnp.uint32),
        task_type='novelty_bandit',
    )
    self.assertEqual(synth_novel.n_arms, 3)
    sig_by_name = {spec.name: spec for spec in synth_novel.agent_signature}
    self.assertEqual(sig_by_name['choice'].n_values, 3)
    self.assertEqual(sig_by_name['reward'].dtype, 'float')
    self.assertFalse(sig_by_name['novel_option'].should_shift)
    self.assertIn('novel_option', synth_novel.inputs)

  def test_crossfold_validation_derives_twostep_signature_from_raw_datasets(
      self,
  ):
    raw_twostep = neuro_dataset.NeuroDataset(
        dictionary={
            'choice': np.array([[0, 1, 0, 1]], dtype=int),
            'reward': np.array([[1, 0, 1, 0]], dtype=int),
            'outcome': np.array([[0, 0, 0, 1]], dtype=int),
            'congruent': np.array([[True, False, True, True]], dtype=bool),
        },
        task_type='twostep',
    )
    crossfold_ds = synthetic_data.generate_crossfold_validation_dataset(
        agentfun=_twostep_agent,
        params_to_apply_to_dataset_1=jnp.array([0.5]),
        params_to_apply_to_dataset_0=jnp.array([0.2]),
        dataset0=raw_twostep,
        dataset1=raw_twostep,
        rng_key=jnp.array([0, 3], dtype=jnp.uint32),
        environment_from_dataset_fn=lambda ds, seed: (
            synthetic_data.environment_from_dataset(ds, rng_seed=seed)
        ),
    )
    self.assertEqual(crossfold_ds.task_type, 'twostep')
    sig_by_name = {spec.name: spec for spec in crossfold_ds.agent_signature}
    self.assertIn('outcome', sig_by_name)
    self.assertTrue(sig_by_name['outcome'].should_shift)
    self.assertIn('outcome', crossfold_ds.inputs)

  def test_environment_from_dataset_handles_nan_padded_reward_probs(self):
    sig = (
        types.ArgSpec('choice', 'int', 2, should_shift=True),
        types.ArgSpec('reward', 'int', 2, should_shift=True),
    )
    reward_probs = np.full((1, 4, 2), 0.7, dtype=np.float32)
    reward_probs[0, 3, :] = np.nan
    dictionary = {
        'choice': np.array([[0, 1, 0, -1]], dtype=int),
        'reward': np.array([[1, 0, 1, -1]], dtype=int),
        'ignore': np.array([[False, False, False, True]], dtype=bool),
        'padding': np.array([[False, False, False, True]], dtype=bool),
        'scalars': reward_probs,
        'scalar_names': ['reward_probs0', 'reward_probs1'],
    }
    real_ds = types.BehavioralChoiceDataset.from_dictionary(
        dictionary, agent_signature=sig, task_type='two_armed_bandit'
    )
    env = synthetic_data.environment_from_dataset(real_ds, rng_seed=0)
    self.assertEqual(env._payout_matrix.shape, (1, 4, 2))
    self.assertTrue(np.all(env._payout_matrix[0, 3, :] == -1))

  def test_vectorized_rollout_handles_two_trials_and_tracks_reward(self):
    # Arm 1 always pays 1, arm 0 always pays 0; with high inverse temperature
    # and forced trial 0 = arm 1, the agent should choose arm 1 on trials 1..5.
    n_sessions, n_trials = 4, 6
    payouts = np.zeros((n_sessions, n_trials, 2), dtype=int)
    payouts[:, :, 1] = 1
    instructed = np.full((n_sessions, n_trials), np.nan)
    instructed[:, 0] = 1.0
    padding = np.zeros((n_sessions, n_trials), dtype=bool)
    padding[0, 4:] = True

    env = synthetic_data.PayoutMatrixObservationEnvironment(
        payouts=payouts, instructed=instructed, padding=padding
    )
    ds = synthetic_data.generate_synthetic_dataset(
        agent_fun=_two_armed_agent,
        agent_params=jnp.array([0.8, 20.0]),
        environment=env,
        n_trials=n_trials,
        n_sessions=n_sessions,
        rng_key=jax.random.PRNGKey(0),
    )
    self.assertTrue(np.all(ds.dictionary['choice'][1:, :] == 1))
    self.assertTrue(np.all(ds.dictionary['choice'][0, :4] == 1))
    self.assertTrue(np.all(ds.dictionary['choice'][0, 4:] == -1))

    # Also verify the n_trials == 2 boundary takes the vectorized path cleanly.
    env2 = synthetic_data.PayoutMatrixObservationEnvironment(
        payouts=payouts[:, :2, :], instructed=instructed[:, :2]
    )
    ds2 = synthetic_data.generate_synthetic_dataset(
        agent_fun=_two_armed_agent,
        agent_params=jnp.array([0.8, 20.0]),
        environment=env2,
        n_trials=2,
        n_sessions=n_sessions,
        rng_key=jax.random.PRNGKey(0),
    )
    self.assertEqual(ds2.dictionary['choice'].shape, (n_sessions, 2))
    self.assertTrue(np.all(ds2.dictionary['choice'] == 1))

  def test_crossfold_validation_handles_empty_fold(self):
    single_session = neuro_dataset.NeuroDataset(
        dictionary={
            'choice': np.array([[0, 1, 0, 1]], dtype=int),
            'reward': np.array([[1, 0, 1, 0]], dtype=int),
            'scalars': np.full((1, 4, 2), 0.5, dtype=np.float32),
            'scalar_names': ['reward_probs0', 'reward_probs1'],
        },
        task_type='two_armed_bandit',
    )
    empty_fold = single_session.slice(lambda x: x[1::2])
    env_fn = lambda ds, seed: synthetic_data.environment_from_dataset(
        ds, rng_seed=seed
    )

    def _bias_agent(*, params, agent_state, **unused_kwargs):
      return jnp.array([-params[0], params[0]]), agent_state

    synth_from_0 = synthetic_data.generate_crossfold_validation_dataset(
        agentfun=_bias_agent,
        params_to_apply_to_dataset_1=jnp.array([-20.0]),
        params_to_apply_to_dataset_0=jnp.array([20.0]),
        dataset0=single_session,
        dataset1=empty_fold,
        rng_key=jax.random.PRNGKey(0),
        environment_from_dataset_fn=env_fn,
        include_original_scalars=True,
    )
    self.assertEqual(synth_from_0.dictionary['choice'].shape, (1, 4))
    self.assertTrue(np.all(synth_from_0.dictionary['choice'][:, 1:] == 1))
    self.assertEqual(
        synth_from_0.dictionary['scalar_names'],
        ['reward_probs0', 'reward_probs1'],
    )

    synth_from_1 = synthetic_data.generate_crossfold_validation_dataset(
        agentfun=_bias_agent,
        params_to_apply_to_dataset_1=jnp.array([20.0]),
        params_to_apply_to_dataset_0=jnp.array([-20.0]),
        dataset0=empty_fold,
        dataset1=single_session,
        rng_key=jax.random.PRNGKey(0),
        environment_from_dataset_fn=env_fn,
        include_original_scalars=True,
    )
    self.assertEqual(synth_from_1.dictionary['choice'].shape, (1, 4))
    self.assertTrue(np.all(synth_from_1.dictionary['choice'][:, 1:] == 1))

    empty_without_reward = neuro_dataset.BehavioralChoiceDataset(dictionary={})
    synth_no_reward = synthetic_data.generate_crossfold_validation_dataset(
        agentfun=_bias_agent,
        params_to_apply_to_dataset_1=jnp.array([-20.0]),
        params_to_apply_to_dataset_0=jnp.array([20.0]),
        dataset0=single_session,
        dataset1=empty_without_reward,
        rng_key=jax.random.PRNGKey(0),
        environment_from_dataset_fn=env_fn,
    )
    self.assertEqual(synth_no_reward.dictionary['choice'].shape, (1, 4))

    with self.assertRaisesRegex(ValueError, 'At least one fold'):
      synthetic_data.generate_crossfold_validation_dataset(
          agentfun=_bias_agent,
          params_to_apply_to_dataset_1=jnp.array([20.0]),
          params_to_apply_to_dataset_0=jnp.array([-20.0]),
          dataset0=empty_fold,
          dataset1=empty_fold,
          rng_key=jax.random.PRNGKey(0),
          environment_from_dataset_fn=env_fn,
      )


if __name__ == '__main__':
  absltest.main()
