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

from typing import Any
from unittest import mock

from absl.testing import absltest
from absl.testing import parameterized
import chex
from datadiver.library import choice_prediction_dataset
from datadiver.library import jax_model_fitting
from flax import linen as nn
import jax
import jax.numpy as jnp
import numpy as np
import optax


def initialize_if_none(agent_state):
  if agent_state is None:
    agent_state = jnp.array(0)
  return agent_state


def _agent_fun_for_test(*, choice, reward, params, agent_state, **unused_kwargs):  # pylint: disable=unused-argument
  return (jnp.array([0, 0]), jnp.array(0))


def _noinfo_agent_fun_for_test(*, choice, reward, params, agent_state, **unused_kwargs):  # pylint: disable=unused-argument
  return (jnp.array([0, 0]), jnp.array(0))


class ProcessOneTrial(parameterized.TestCase):

  @parameterized.parameters([
      dict(returned_logits=[0.1, 0.2], expected_lls=[-0.744, -0.644]),
      dict(returned_logits=[-0.1, 0.2], expected_lls=[-0.854, -0.554]),
      dict(returned_logits=[-0.1, -0.2], expected_lls=[-0.644, -0.744]),
      dict(returned_logits=[1.0, -0.2], expected_lls=[-0.263, -1.463]),
  ])
  def test_with_dummy_agent(self, returned_logits, expected_lls):
    agent_fun = (
        lambda *, choice, reward, params, agent_state, **unused_kwargs: (
            jnp.array(returned_logits),
            agent_state,
        )
    )
    agent_state_val = jnp.array(27)
    ll_state = (0.0, agent_state_val)
    for next_choice in range(2):
      inputs_targets = choice_prediction_dataset.ChoicePredictionDataset(
          inputs={
              'choice': jnp.array(1),
              'reward': jnp.array(0),
          },
          next_choice=jnp.array(next_choice),
          next_ignore=jnp.array(0),
      )
      new_ll_state, _ = jax_model_fitting._process_one_trial(
          ll_state,
          inputs_targets,
          agent_fun=agent_fun,  # pyrefly: ignore[bad-argument-type]
          params=None,
          expected_output_shape=None,
          compute_predictions=False,
      )
      self.assertLen(new_ll_state, 2)
      np.testing.assert_almost_equal(
          new_ll_state[0], expected_lls[next_choice], decimal=3
      )
      self.assertEqual(agent_state_val, new_ll_state[1])

  @parameterized.parameters([
      dict(returned_state=12),
      dict(returned_state=None),
      dict(returned_state=[]),
      dict(returned_state='some string'),
  ])
  def test_invalid_state_raises_value_error(self, returned_state):
    agent_fun = (
        lambda *, choice, reward, params, agent_state, **unused_kwargs: (
            jnp.zeros((2,)),
            returned_state,
        )
    )
    ll_state = (0.0, None)
    for next_choice in range(2):
      inputs_targets = choice_prediction_dataset.ChoicePredictionDataset(
          inputs={
              'choice': jnp.array(1),
              'reward': jnp.array(0),
          },
          next_choice=jnp.array(next_choice),
          next_ignore=jnp.array(0),
      )
      with self.assertRaises(ValueError):
        jax_model_fitting._process_one_trial(
            ll_state,
            inputs_targets,
            agent_fun=agent_fun,  # pyrefly: ignore[bad-argument-type]
            params=None,
            expected_output_shape=None,
            compute_predictions=False,
        )

  @parameterized.parameters([
      dict(returned_logits=[0.1, 0.2], expected_lls=[-0.744, -0.644]),
      dict(returned_logits=[0.1, 0.2, 0.3], expected_lls=None),
  ])
  def test_with_shape_check(self, returned_logits, expected_lls):
    agent_fun = (
        lambda *, choice, reward, params, agent_state, **unused_kwargs: (
            jnp.array(returned_logits),
            agent_state,
        )
    )
    agent_state_val = jnp.array(27)
    ll_state = (0.0, agent_state_val)
    for next_choice in range(2):
      inputs_targets = choice_prediction_dataset.ChoicePredictionDataset(
          inputs={
              'choice': jnp.array(1),
              'reward': jnp.array(0),
          },
          next_choice=jnp.array(next_choice),
          next_ignore=jnp.array(0),
      )
      new_ll_state, _ = jax_model_fitting._process_one_trial(
          ll_state,
          inputs_targets,
          agent_fun=agent_fun,  # pyrefly: ignore[bad-argument-type]
          params=None,
          expected_output_shape=(2,),
          compute_predictions=False,
      )
      self.assertLen(new_ll_state, 2)
      if expected_lls is None:
        self.assertLess(new_ll_state[0], jax_model_fitting.LARGE_NUMBER)
      else:
        np.testing.assert_almost_equal(
            new_ll_state[0], expected_lls[next_choice], decimal=3
        )
      self.assertEqual(agent_state_val, new_ll_state[1])

  @parameterized.parameters(
      [dict(compute_predictions=True), dict(compute_predictions=False)]
  )
  def test_with_session_over(self, compute_predictions):
    returned_logits = [0.1, 0.2, 0.3]
    agent_fun = (
        lambda *, choice, reward, params, agent_state, **unused_kwargs: (
            jnp.array(returned_logits),
            agent_state + 1,
        )
    )
    agent_state_val = jnp.array(np.pi)
    ll_state = (0.0, agent_state_val)
    inputs_targets = choice_prediction_dataset.ChoicePredictionDataset(
        inputs={
            'choice': jnp.array(-1),
            'reward': jnp.array(-1),
        },
        next_choice=jnp.array(-1),
        next_ignore=jnp.array(1),
    )
    new_ll_state, _ = jax_model_fitting._process_one_trial(
        ll_state,
        inputs_targets,
        agent_fun=agent_fun,  # pyrefly: ignore[bad-argument-type]
        params=None,
        logits_shape=(3,),
        expected_output_shape=None,
        compute_predictions=compute_predictions,
    )
    np.testing.assert_almost_equal(new_ll_state[0], ll_state[0])
    np.testing.assert_almost_equal(new_ll_state[1], ll_state[1])

  @parameterized.parameters(
      [dict(compute_predictions=True), dict(compute_predictions=False)]
  )
  def test_with_predictions_output(self, compute_predictions):
    returned_logits = [0.1, 0.2]
    expected_lls = [-0.744, -0.644]
    agent_fun = (
        lambda *, choice, reward, params, agent_state, **unused_kwargs: (
            jnp.array(returned_logits),
            agent_state,
        )
    )
    agent_state_val = jnp.array(np.pi)
    ll_state = (0.0, agent_state_val)
    for next_choice in range(2):
      inputs_targets = choice_prediction_dataset.ChoicePredictionDataset(
          inputs={
              'choice': jnp.array(1),
              'reward': jnp.array(0),
          },
          next_choice=jnp.array(next_choice),
          next_ignore=jnp.array(0),
      )
      new_ll_state, predictions = jax_model_fitting._process_one_trial(
          ll_state,
          inputs_targets,
          agent_fun=agent_fun,  # pyrefly: ignore[bad-argument-type]
          params=None,
          expected_output_shape=None,
          compute_predictions=compute_predictions,
      )
      self.assertLen(new_ll_state, 2)
      np.testing.assert_almost_equal(
          new_ll_state[0], expected_lls[next_choice], decimal=3
      )
      self.assertEqual(agent_state_val, new_ll_state[1])
      if compute_predictions:
        expected_predictions = {
            'choice_logits': returned_logits,
            'chosen_logprob': expected_lls[next_choice],
            'agent_state': agent_state_val,
        }
        for k, v in expected_predictions.items():
          self.assertIn(k, predictions)
          np.testing.assert_almost_equal(predictions[k], v, decimal=3)
      else:
        self.assertLen(predictions, 1)

  @parameterized.parameters([
      dict(
          ignore_next=0,
          expected_lls=(-0.744, -0.644),
          returned_logits=(0.1, 0.2),
      ),
      dict(ignore_next=1, expected_lls=(0.0, 0.0), returned_logits=(0.1, 0.2)),
      dict(
          ignore_next=1,
          expected_lls=(0.0, 0.0),
          returned_logits=(np.nan, np.nan),
      ),
  ])
  def test_with_ignore_next(self, ignore_next, expected_lls, returned_logits):
    agent_fun = (
        lambda *, choice, reward, params, agent_state, **unused_kwargs: (
            jnp.array(returned_logits),
            agent_state,
        )
    )
    agent_state_val = jnp.array(27)
    ll_state = (0.0, agent_state_val)
    for next_choice in range(2):
      inputs_targets = choice_prediction_dataset.ChoicePredictionDataset(
          inputs={
              'choice': jnp.array(1),
              'reward': jnp.array(0),
          },
          next_choice=jnp.array(next_choice),
          next_ignore=jnp.array(ignore_next),
      )
      new_ll_state, _ = jax_model_fitting._process_one_trial(
          ll_state,
          inputs_targets,
          agent_fun=agent_fun,  # pyrefly: ignore[bad-argument-type]
          params=None,
          expected_output_shape=None,
          compute_predictions=False,
      )
      self.assertLen(new_ll_state, 2)
      np.testing.assert_almost_equal(
          new_ll_state[0], expected_lls[next_choice], decimal=3
      )
      self.assertEqual(agent_state_val, new_ll_state[1])

  @parameterized.parameters([
      dict(choice=0, reward=0),
      dict(choice=0, reward=1),
      dict(choice=1, reward=0),
      dict(choice=1, reward=1),
  ])
  def test_with_parameterized_agent(self, choice, reward):
    class Linear(nn.Module):

      @nn.compact
      def __call__(self, x):
        return nn.Dense(features=2, kernel_init=nn.initializers.ones)(x)

    model = Linear()
    params = model.init(jax.random.PRNGKey(0), jnp.array([0, 0]))

    def agent_fun(*, choice, reward, params, agent_state, **unused_kwargs):
      x = jnp.stack([choice, reward])
      return (model.apply(params, x), agent_state + 1)

    agent_state_val = jnp.array(10)
    ll_state = (0.0, agent_state_val)
    model_output = choice + reward
    expected_logprob = -0.693
    inputs_targets = choice_prediction_dataset.ChoicePredictionDataset(
        inputs={
            'choice': jnp.array(choice),
            'reward': jnp.array(reward),
        },
        next_choice=jnp.array(0),
        next_ignore=jnp.array(0),
    )
    new_ll_state, predictions = jax_model_fitting._process_one_trial(
        ll_state,
        inputs_targets,
        agent_fun=agent_fun,  # pyrefly: ignore[bad-argument-type]
        params=params,  # pyrefly: ignore[bad-argument-type]
        expected_output_shape=(2,),
        compute_predictions=True,
    )
    self.assertLen(new_ll_state, 2)
    np.testing.assert_almost_equal(new_ll_state[0], expected_logprob, decimal=3)
    self.assertEqual(new_ll_state[1], agent_state_val + 1)
    expected_predictions = {
        'choice_logits': [model_output, model_output],
        'chosen_logprob': expected_logprob,
        'agent_state': agent_state_val + 1,
    }
    for k, v in expected_predictions.items():
      self.assertIn(k, predictions)
      np.testing.assert_almost_equal(predictions[k], v, decimal=3)


class ProcessOneSession(parameterized.TestCase):

  @parameterized.parameters([
      dict(returned_logits=[0.1, 0.2], expected_lls=[-0.744, -0.644]),
      dict(returned_logits=[-0.1, 0.2], expected_lls=[-0.854, -0.554]),
      dict(returned_logits=[-0.1, -0.2], expected_lls=[-0.644, -0.744]),
      dict(returned_logits=[1.0, -0.2], expected_lls=[-0.263, -1.463]),
  ])
  def test_with_dummy_agent(self, returned_logits, expected_lls):
    agent_fun = (
        lambda *, choice, reward, params, agent_state, **unused_kwargs: (
            jnp.array(returned_logits),
            initialize_if_none(agent_state),
        )
    )
    for next_choice in range(2):
      choices = np.array([0, 1, next_choice])
      rewards = np.array([0, 0, 0])
      ignores = np.array([0, 0, 0])

      inputs_targets = choice_prediction_dataset.ChoicePredictionDataset(
          inputs={
              'choice': jnp.array(choices[:-1]),
              'reward': jnp.array(rewards[:-1]),
          },
          next_choice=jnp.array(choices[1:]),
          next_ignore=jnp.array(ignores[1:]),
      )
      session_ll, _ = jax_model_fitting._process_one_session(
          0.0,
          inputs_targets,
          agent_fun=agent_fun,  # pyrefly: ignore[bad-argument-type]
          params=None,
          expected_output_shape=None,
          compute_predictions=False,
      )
      expected_ll = expected_lls[choices[1]] + expected_lls[choices[2]]
      np.testing.assert_almost_equal(session_ll, expected_ll, decimal=3)

  @parameterized.parameters(
      [dict(compute_predictions=True), dict(compute_predictions=False)]
  )
  def test_with_predictions_output(self, compute_predictions):
    returned_logits = [0.1, 0.2]
    expected_lls = [-0.744, -0.644]
    agent_fun = (
        lambda *, choice, reward, params, agent_state, **unused_kwargs: (
            jnp.array(returned_logits),
            np.array(
                np.pi,
            ),
        )
    )
    for next_choice in range(2):
      choices = np.array([0, 1, next_choice])
      rewards = np.array([0, 0, 0])
      ignores = np.array([0, 0, 0])
      inputs_targets = choice_prediction_dataset.ChoicePredictionDataset(
          inputs={
              'choice': jnp.array(choices[:-1]),
              'reward': jnp.array(rewards[:-1]),
          },
          next_choice=jnp.array(choices[1:]),
          next_ignore=jnp.array(ignores[1:]),
      )
      session_ll, (_, predictions) = jax_model_fitting._process_one_session(
          0.0,
          inputs_targets,
          agent_fun=agent_fun,  # pyrefly: ignore[bad-argument-type]
          params=None,
          expected_output_shape=None,
          compute_predictions=compute_predictions,
      )
      chosen_logprob = np.array(
          [expected_lls[choices[1]], expected_lls[choices[2]]]
      )
      expected_ll = chosen_logprob[0] + chosen_logprob[1]
      np.testing.assert_almost_equal(session_ll, expected_ll, decimal=3)
      if compute_predictions:
        expected_predictions = {
            'choice_logits': np.array([returned_logits, returned_logits]),
            'chosen_logprob': chosen_logprob,
            'agent_state': np.array(
                np.pi,
            ),
        }
        for k, v in expected_predictions.items():
          self.assertIn(k, predictions)
          np.testing.assert_almost_equal(predictions[k], v, decimal=3)
      else:
        self.assertLen(predictions, 1)

  @parameterized.parameters([dict(ignore_next=0), dict(ignore_next=1)])
  def test_with_ignore_next(self, ignore_next):
    returned_logits = [0.1, 0.2]
    expected_lls = [0.0, 0.0] if ignore_next else [-0.744, -0.644]
    agent_fun = (
        lambda *, choice, reward, params, agent_state, **unused_kwargs: (
            jnp.array(returned_logits),
            initialize_if_none(agent_state),
        )
    )
    for next_choice in range(2):
      choices = np.array([0, 1, next_choice])
      rewards = np.array([0, 0, 0])
      ignores = np.array([0, ignore_next, ignore_next])
      inputs_targets = choice_prediction_dataset.ChoicePredictionDataset(
          inputs={
              'choice': jnp.array(choices[:-1]),
              'reward': jnp.array(rewards[:-1]),
          },
          next_choice=jnp.array(choices[1:]),
          next_ignore=jnp.array(ignores[1:]),
      )
      session_ll, _ = jax_model_fitting._process_one_session(
          0.0,
          inputs_targets,
          agent_fun=agent_fun,  # pyrefly: ignore[bad-argument-type]
          params=None,
          expected_output_shape=None,
          compute_predictions=False,
      )
      expected_ll = expected_lls[choices[1]] + expected_lls[choices[2]]
      np.testing.assert_almost_equal(session_ll, expected_ll, decimal=3)

  @parameterized.parameters([
      dict(choice=0, reward=0),
      dict(choice=0, reward=1),
      dict(choice=1, reward=0),
      dict(choice=1, reward=1),
  ])
  def test_with_parameterized_agent(self, choice, reward):
    class Linear(nn.Module):

      @nn.compact
      def __call__(self, x):
        return nn.Dense(features=2, kernel_init=nn.initializers.ones)(x)

    model = Linear()
    params = model.init(jax.random.PRNGKey(0), jnp.array([0, 0]))

    def agent_fun(*, choice, reward, params, agent_state, **unused_kwargs):
      x = jnp.stack([choice, reward])
      if agent_state is None:
        current_agent_state = jnp.array(10)
      else:
        current_agent_state = agent_state + 1
      return (model.apply(params, x), current_agent_state)

    model_output = choice + reward
    expected_logprob = -0.693
    choices = np.ones(3) * choice
    rewards = np.ones(3) * reward
    ignores = np.zeros_like(choices)
    inputs_targets = choice_prediction_dataset.ChoicePredictionDataset(
        inputs={
            'choice': jnp.array(choices[:-1]),
            'reward': jnp.array(rewards[:-1]),
        },
        next_choice=jnp.array(choices[1:]),
        next_ignore=jnp.array(ignores[1:]),
    )
    sess_ll, (sess_ll_0, predictions) = jax_model_fitting._process_one_session(
        0.0,
        inputs_targets,
        agent_fun=agent_fun,  # pyrefly: ignore[bad-argument-type]
        params=params,  # pyrefly: ignore[bad-argument-type]
        expected_output_shape=(2,),
        compute_predictions=True,
    )
    expected_ll = expected_logprob * 2
    np.testing.assert_almost_equal(sess_ll, expected_ll, decimal=3)
    expected_predictions = {
        'choice_logits': [
            [model_output, model_output],
            [model_output, model_output],
        ],
        'chosen_logprob': [expected_logprob, expected_logprob],
        'agent_state': np.array([10, 11]),
    }
    for k, v in expected_predictions.items():
      self.assertIn(k, predictions)
      np.testing.assert_almost_equal(predictions[k], v, decimal=3)

    sess_ll, (sess_ll_1, _) = jax_model_fitting._process_one_session(
        sess_ll,
        inputs_targets,
        agent_fun=agent_fun,  # pyrefly: ignore[bad-argument-type]
        params=params,  # pyrefly: ignore[bad-argument-type]
        expected_output_shape=(2,),
        compute_predictions=True,
    )
    np.testing.assert_almost_equal(sess_ll, sess_ll_0 + sess_ll_1)


class TrainToConvergenceTest(parameterized.TestCase):

  def test_session_over_does_not_affect_gradients(self):
    dataset = choice_prediction_dataset.ChoicePredictionDataset(
        inputs={
            'choice': jnp.array([[0, 0, -1]]),
            'reward': jnp.array([[0, 0, -1]]),
        },
        next_choice=jnp.array([[0, -1, -1]]),
        next_ignore=jnp.array([[0, 1, 1]]),
    )

    def agent_fun(*, choice, reward, params, agent_state, **unused_kwargs):
      del choice, params, unused_kwargs
      if agent_state is None:
        agent_state = jnp.zeros((2,))
      logits_and_state = reward ** agent_state[0] + jnp.ones((2,)) * np.pi
      return logits_and_state, logits_and_state

    params, score = jax_model_fitting._train_to_convergence(
        agent_fun=agent_fun,  # pyrefly: ignore[bad-argument-type]
        dataset=dataset,
        rng=jax.random.PRNGKey(0),
    )
    self.assertIsNotNone(params)
    self.assertFalse(np.isnan(params).any())
    self.assertFalse(np.isnan(score).any())

  def test_exit_early_on_nan(self):
    dataset = choice_prediction_dataset.ChoicePredictionDataset(
        inputs={
            'choice': jnp.array([[0]]),
            'reward': jnp.array([[0]]),
        },
        next_choice=jnp.array([[0]]),
        next_ignore=jnp.array([[0]]),
    )

    def nan_agent_fun(*, choice, reward, params, agent_state, **unused_kwargs):
      del choice, reward, unused_kwargs
      if agent_state is None:
        agent_state = jnp.array(0.0)
      return jnp.array([jnp.nan, jnp.nan]) * params[0], agent_state

    params, score = jax_model_fitting._train_to_convergence(
        agent_fun=nan_agent_fun,  # pyrefly: ignore[bad-argument-type]
        dataset=dataset,
        rng=jax.random.PRNGKey(0),
        n_params=2,
    )
    self.assertTrue(np.isnan(params).any())
    self.assertTrue(np.isnan(score))


class TwoFoldCrossValidationTest(parameterized.TestCase):

  def test_get_likelihoods(self):
    random_state = np.random.RandomState(123)
    choices = random_state.randint(0, 1, (20, 11))
    r = random_state.randint(0, 1, (20, 10))
    c = choices[:, :-1]
    next_c = choices[:, 1:]
    ignore = np.zeros_like(c)

    dataset = choice_prediction_dataset.ChoicePredictionDataset(
        inputs={
            'choice': jnp.array(c),
            'reward': jnp.array(r),
        },
        next_choice=jnp.array(next_c),
        next_ignore=jnp.array(ignore),
    )

    normalized_likelihood, summary = (
        jax_model_fitting.choice_prediction_twofold_crossvalidation(
            dataset=dataset,
            agent_fun=_agent_fun_for_test,  # pyrefly: ignore[bad-argument-type]
            expected_output_shape=(2,),
        )
    )

    np.testing.assert_almost_equal(normalized_likelihood, 0.5, decimal=2)  # pyrefly: ignore[bad-argument-type]
    np.testing.assert_almost_equal(
        normalized_likelihood, summary['normalized_likelihood'], decimal=10  # pyrefly: ignore[bad-argument-type]
    )

  def test_get_likelihoods_with_lbfgs(self):
    random_state = np.random.RandomState(123)
    choices = random_state.randint(0, 1, (20, 11))
    r = random_state.randint(0, 1, (20, 10))
    c = choices[:, :-1]
    next_c = choices[:, 1:]
    ignore = np.zeros_like(c)

    dataset = choice_prediction_dataset.ChoicePredictionDataset(
        inputs={
            'choice': jnp.array(c),
            'reward': jnp.array(r),
        },
        next_choice=jnp.array(next_c),
        next_ignore=jnp.array(ignore),
    )

    normalized_likelihood, summary = (
        jax_model_fitting.choice_prediction_twofold_crossvalidation(
            dataset=dataset,
            agent_fun=_agent_fun_for_test,  # pyrefly: ignore[bad-argument-type]
            expected_output_shape=(2,),
            is_lbfgs=True,
            optimizer=optax.lbfgs(),
        )
    )

    np.testing.assert_almost_equal(normalized_likelihood, 0.5, decimal=2)  # pyrefly: ignore[bad-argument-type]
    np.testing.assert_almost_equal(
        normalized_likelihood, summary['normalized_likelihood'], decimal=10  # pyrefly: ignore[bad-argument-type]
    )

  def test_get_likelihoods_with_noinfo_agent(self):
    random_state = np.random.RandomState(456)

    choices_data = random_state.randint(0, 2, (20, 10))
    rewards_data = random_state.randint(0, 2, (20, 10))

    input_choices = choices_data[:, :-1]
    input_rewards = rewards_data[:, :-1]

    target_next_choices = choices_data[:, 1:]
    target_ignores = np.zeros_like(input_rewards, dtype=int)

    dataset = choice_prediction_dataset.ChoicePredictionDataset(
        inputs={
            'choice': jnp.array(input_choices),
            'reward': jnp.array(input_rewards),
        },
        next_choice=jnp.array(target_next_choices),
        next_ignore=jnp.array(target_ignores),
    )

    normalized_likelihood, summary = (
        jax_model_fitting.choice_prediction_twofold_crossvalidation(
            dataset=dataset,
            agent_fun=_noinfo_agent_fun_for_test,  # pyrefly: ignore[bad-argument-type]
            expected_output_shape=(2,),
        )
    )

    np.testing.assert_almost_equal(normalized_likelihood, 0.5, decimal=2)  # pyrefly: ignore[bad-argument-type]
    np.testing.assert_almost_equal(
        normalized_likelihood, summary['normalized_likelihood'], decimal=10  # pyrefly: ignore[bad-argument-type]
    )


class JaxModelFittingTestExtras(parameterized.TestCase):

  @parameterized.parameters([
      dict(nll=0.1, n_valid_trials=10, exp_result=0.99),
      dict(nll=1.0, n_valid_trials=10, exp_result=0.905),
      dict(nll=-0.1, n_valid_trials=10, exp_result=1.01),
      dict(nll=0.1, n_valid_trials=100, exp_result=0.999),
      dict(nll=1.0, n_valid_trials=100, exp_result=0.99),
      dict(nll=-0.1, n_valid_trials=100, exp_result=1.001),
  ])
  def test_negloglik_to_normlik(self, nll, n_valid_trials, exp_result):
    np.testing.assert_almost_equal(
        jax_model_fitting._negloglik_to_normlik(nll, n_valid_trials),
        exp_result,
        decimal=3,
    )

  @parameterized.parameters([
      dict(score=1.0, best_score=1.0, eps=0.01, expected=True),
      dict(score=1.005, best_score=1.0, eps=0.01, expected=True),
      dict(score=1.02, best_score=1.0, eps=0.01, expected=False),
      dict(score=0.0, best_score=0.0, eps=0.01, expected=True),
      dict(score=1e-10, best_score=0.0, eps=0.01, expected=True),
      dict(score=0.05, best_score=0.0, eps=0.01, expected=False),
      dict(score=-1.0, best_score=-1.0, eps=0.01, expected=True),
      dict(score=-1.005, best_score=-1.0, eps=0.01, expected=True),
      dict(score=-1.02, best_score=-1.0, eps=0.01, expected=False),
      dict(score=-2.0, best_score=-1.0, eps=0.01, expected=False),
  ])
  def test_score_match(self, score, best_score, eps, expected):
    self.assertEqual(
        jax_model_fitting._score_match(score, best_score, eps),
        expected,
    )


class TestEvaluation(parameterized.TestCase):

  @parameterized.parameters([
      dict(
          choices=np.array([[1, 1]]), rewards=np.array([[1, 1]]), exp_score=1.0
      ),
      dict(
          choices=np.array([[1, 0]]), rewards=np.array([[1, 1]]), exp_score=0.0
      ),
  ])
  def test_evaluate(self, choices, rewards, exp_score):
    large_number = 1e5

    def _win_stay_lose_switch(
        *, choice, reward, params, agent_state, **unused_kwargs
    ):
      del params, unused_kwargs
      if agent_state is None:
        current_agent_state = jnp.zeros(2)
      else:
        current_agent_state = agent_state
      reward_for_update = 2 * reward - 1
      new_agent_state = current_agent_state.at[choice].set(
          large_number * reward_for_update
      )
      new_agent_state = new_agent_state.at[1 - choice].set(
          large_number * -reward_for_update
      )
      return new_agent_state, new_agent_state

    dataset_formatted = choice_prediction_dataset.ChoicePredictionDataset(
        inputs={
            'choice': jnp.array(choices[:, :-1]),
            'reward': jnp.array(rewards[:, :-1]),
        },
        next_choice=jnp.array(choices[:, 1:]),
        next_ignore=jnp.array(np.zeros_like(choices)[:, 1:]),
    )

    pred_score, _ = jax_model_fitting.evaluate_choice_prediction_model(
        agent_fun=_win_stay_lose_switch,  # pyrefly: ignore[bad-argument-type]
        dataset=dataset_formatted,
        params=None,
    )

    np.testing.assert_almost_equal(exp_score, pred_score)  # pyrefly: ignore[bad-argument-type]


class ChoicePredictionDatasetTest(parameterized.TestCase):

  def test_matching_lengths_succeeds(self):
    dataset = choice_prediction_dataset.ChoicePredictionDataset(
        inputs={
            'choice': jnp.array([1, 2, 3]),
            'reward': jnp.array([0, 1, 0]),
        },
        next_choice=jnp.array([2, 3, 4]),
        next_ignore=jnp.array([0, 0, 0]),
    )
    self.assertLen(dataset.next_choice, 3)

  def test_mismatched_lengths_raises_value_error(self):
    with self.assertRaisesRegex(ValueError, 'must have the same length'):
      choice_prediction_dataset.ChoicePredictionDataset(
          inputs={
              'choice': jnp.array([1, 2, 3]),
              'reward': jnp.array([0, 1]),  # length 2
          },
          next_choice=jnp.array([2, 3, 4]),  # length 3
          next_ignore=jnp.array([0, 0, 0]),  # length 3
      )


def _agent(
    *,
    params: chex.Array,
    agent_state: Any,
    **inputs: jax.typing.ArrayLike,
) -> tuple[chex.Array, Any]:
  """Tiny agent: a decaying choice-reward trace drives a logistic choice."""
  params = jnp.asarray(params)
  choice = jnp.asarray(inputs['choice'])
  reward = jnp.asarray(inputs['reward'])
  if agent_state is None:
    agent_state = jnp.zeros(())
  agent_state = 0.8 * agent_state + 0.2 * (2 * choice - 1) * (2 * reward - 1)
  logit = params[0] * agent_state + params[1]
  return jnp.stack([-logit, logit]), agent_state


def _agent_nan_on_padding(
    *,
    params: chex.Array,
    agent_state: Any,
    **inputs: jax.typing.ArrayLike,
) -> tuple[chex.Array, Any]:
  """Like _agent, but NaN (with NaN gradients) on padded inputs (-1)."""
  logits, agent_state = _agent(params=params, agent_state=agent_state, **inputs)
  bias = jnp.asarray(params)[1] * jnp.sqrt(jnp.asarray(inputs['reward']) + 0.5)
  return logits + jnp.stack([-bias, bias]), agent_state


def _make_dataset() -> choice_prediction_dataset.ChoicePredictionDataset:
  rng = np.random.default_rng(0)
  shape = (4, 20)
  data: dict[str, chex.Array] = {
      'choice': rng.integers(0, 2, size=shape),
      'reward': rng.integers(0, 2, size=shape),
      'ignore': np.zeros(shape, dtype=bool),
  }
  return choice_prediction_dataset.make_choice_prediction_dataset(
      data, input_fields=['choice', 'reward']
  )


def _make_ragged_dataset() -> choice_prediction_dataset.ChoicePredictionDataset:
  """Sessions of different lengths, padded with -1 like the dataset loaders."""
  rng = np.random.default_rng(1)
  lengths = [20, 7, 13, 1, 16, 9]
  shape = (len(lengths), max(lengths))
  choice = rng.integers(0, 2, size=shape)
  reward = rng.integers(0, 2, size=shape)
  ignore = rng.random(shape) < 0.1
  for i, length in enumerate(lengths):
    choice[i, length:] = -1
    reward[i, length:] = -1
    ignore[i, length:] = True
  data: dict[str, chex.Array] = {
      'choice': choice,
      'reward': reward,
      'ignore': ignore,
  }
  return choice_prediction_dataset.make_choice_prediction_dataset(
      data, input_fields=['choice', 'reward']
  )


class ParallelSessionsTest(parameterized.TestCase):

  @parameterized.named_parameters(
      ('agent', _agent),
      ('agent_nan_on_padding', _agent_nan_on_padding),
  )
  def test_likelihood_and_gradient_finite_on_ragged_dataset(self, agent):
    dataset = _make_ragged_dataset()
    params = jnp.array([0.7, -0.3])

    def nll(p):
      return jax_model_fitting._compute_nll(
          p,
          agent,
          dataset=dataset,
          expected_output_shape=(2,),
          verbose=False,
      )

    value_and_grad = jax.value_and_grad(nll, has_aux=True)
    (total_nll, (sess_nll, _)), grad = value_and_grad(params)

    self.assertTrue(np.isfinite(total_nll))
    self.assertTrue(np.all(np.isfinite(sess_nll)))
    np.testing.assert_allclose(total_nll, jnp.sum(sess_nll), rtol=1e-6)
    # The parallel vmap version also runs the agent on padded trials. With
    # _agent_nan_on_padding, its gradient is only finite because a vmapped
    # `lax.cond` doesn't propagate gradients into the branch it discards.
    self.assertTrue(np.all(np.isfinite(grad)))

  def test_predictions_on_ragged_dataset(self):
    dataset = _make_ragged_dataset()
    params = jnp.array([0.7, -0.3])

    _, (_, predictions) = jax_model_fitting._compute_nll(
        params,
        _agent,
        dataset=dataset,
        compute_predictions=True,
        verbose=False,
    )

    self.assertIn('choice_logits', predictions)
    self.assertIn('chosen_logprob', predictions)
    self.assertIn('agent_state', predictions)
    for key, val in predictions.items():
      self.assertTrue(
          np.all(np.isfinite(val)),  # pyrefly: ignore[no-matching-overload]
          f'Predictions for {key} contain non-finite values.',
      )

  def test_crossvalidation_on_ragged_dataset(self):
    norm_lik, summary = (
        jax_model_fitting.choice_prediction_twofold_crossvalidation(
            agent_fun=_agent,
            dataset=_make_ragged_dataset(),
            n_params=2,
            n_steps_per_epoch_grad_descent=10,
            n_epochs_grad_descent=10,
            max_attempts_grad_descent=2,
            n_converged_to_best=1,
            expected_output_shape=(2,),
            verbose=False,
        )
    )

    self.assertIsNotNone(norm_lik)
    self.assertGreater(norm_lik, 0.0)
    self.assertLessEqual(norm_lik, 1.0)
    self.assertIn('params0', summary)
    self.assertIn('params1', summary)


def _agent_nan(
    *,
    params: chex.Array,
    agent_state: Any,
    **inputs: jax.typing.ArrayLike,
) -> tuple[chex.Array, Any]:
  """Like _agent, but its logits are always NaN."""
  logits, agent_state = _agent(params=params, agent_state=agent_state, **inputs)
  return logits * jnp.nan, agent_state


def _nll(params, agent, dataset):
  return jax_model_fitting._compute_nll(
      jnp.asarray(params),
      agent,
      dataset=dataset,
      expected_output_shape=(2,),
      verbose=False,
  )[0]


class LbfgsTest(absltest.TestCase):

  def _run_loop(self, agent, **kwargs):
    loop_kwargs = {
        'dataset': _make_ragged_dataset(),
        'agent_fun': agent,
        'optimizer': optax.lbfgs(),
        'n_params': 2,
        'max_iterations': 300,
        'convergence_thresh': 1e-6,
        'expected_output_shape': (2,),
        'verbose': False,
        'is_lbfgs': True,
    }
    loop_kwargs.update(kwargs)
    return jax_model_fitting._run_optimization_loop(
        jax.random.PRNGKey(0), **loop_kwargs
    )

  def test_fit_converges_to_minimum(self):
    dataset = _make_ragged_dataset()

    params, score = jax_model_fitting.fit_choice_prediction_model(
        agent_fun=_agent,
        dataset=dataset,
        n_params=2,
        n_converged_to_best=1,
        expected_output_shape=(2,),
        verbose=False,
    )

    grad = jax.grad(_nll)(jnp.asarray(params), _agent, dataset)
    self.assertLess(np.max(np.abs(grad)), 1e-4 * score)

  def test_fit_is_at_least_as_good_as_adabelief(self):
    def fit(**kwargs):
      return jax_model_fitting.fit_choice_prediction_model(
          agent_fun=_agent,
          dataset=_make_ragged_dataset(),
          n_params=2,
          n_converged_to_best=1,
          expected_output_shape=(2,),
          verbose=False,
          **kwargs,
      )[1]

    lbfgs_score = fit()
    adabelief_score = fit(
        optimizer=optax.adabelief(learning_rate=5e-2), is_lbfgs=False
    )

    self.assertLessEqual(lbfgs_score, adabelief_score * (1 + 1e-6))

  def test_loop_lowers_nll(self):
    dataset = _make_ragged_dataset()
    initial_params = jax.random.normal(jax.random.PRNGKey(0), shape=(2,))

    params, nll = self._run_loop(_agent, dataset=dataset)

    self.assertLess(nll, _nll(initial_params, _agent, dataset))
    self.assertLess(
        _nll(params, _agent, dataset), _nll(initial_params, _agent, dataset)
    )

  def test_loop_stops_after_max_iterations(self):
    _, nll = self._run_loop(_agent, max_iterations=2)

    self.assertTrue(np.isfinite(nll))

  def test_loop_stops_if_nll_is_nan(self):
    _, nll = self._run_loop(_agent_nan)

    self.assertTrue(np.isnan(nll))

  def test_crossvalidation_passes_lbfgs_settings_to_loop(self):
    opt_loop = mock.Mock(return_value=(jnp.zeros(2), jnp.array(1.0)))

    with mock.patch.object(
        jax_model_fitting, '_run_optimization_loop', opt_loop
    ):
      jax_model_fitting.choice_prediction_twofold_crossvalidation(
          agent_fun=_agent,
          dataset=_make_dataset(),
          n_params=2,
          n_converged_to_best=1,
          n_epochs_grad_descent=7,
          convergence_thresh_grad_descent=1e-3,
          verbose=False,
      )

    # One attempt per fold.
    self.assertEqual(opt_loop.call_count, 2)
    self.assertTrue(opt_loop.call_args.kwargs['is_lbfgs'])
    self.assertEqual(opt_loop.call_args.kwargs['max_iterations'], 7)
    self.assertEqual(opt_loop.call_args.kwargs['convergence_thresh'], 1e-3)

  def test_fit_passes_non_lbfgs_flag_to_loop(self):
    opt_loop = mock.Mock(return_value=(jnp.zeros(2), jnp.array(1.0)))

    with mock.patch.object(
        jax_model_fitting, '_run_optimization_loop', opt_loop
    ):
      jax_model_fitting.fit_choice_prediction_model(
          agent_fun=_agent,
          dataset=_make_dataset(),
          optimizer=optax.adabelief(learning_rate=5e-2),
          is_lbfgs=False,
          n_params=2,
          n_converged_to_best=1,
          verbose=False,
      )

    opt_loop.assert_called_once()
    self.assertFalse(opt_loop.call_args.kwargs['is_lbfgs'])

  def test_fit_fallback_behavior_return_best_vs_default_fail(self):
    opt_loop = mock.Mock(
        side_effect=[
            (jnp.array([1.0, 2.0]), jnp.array(10.0)),
            (jnp.array([3.0, 4.0]), jnp.array(5.0)),
        ]
    )
    with mock.patch.object(
        jax_model_fitting, '_run_optimization_loop', opt_loop
    ):
      params, score = jax_model_fitting.fit_choice_prediction_model(
          agent_fun=_agent,
          dataset=_make_dataset(),
          n_params=2,
          max_attempts_grad_descent=1,
          n_converged_to_best=2,
          score_match_eps=1e-6,
          fallback_behavior='return_best',
          verbose=False,
      )
    np.testing.assert_allclose(params, np.array([3.0, 4.0]))
    self.assertAlmostEqual(score, 5.0)

    opt_loop_fail = mock.Mock(
        side_effect=[
            (jnp.array([1.0, 2.0]), jnp.array(10.0)),
            (jnp.array([3.0, 4.0]), jnp.array(5.0)),
        ]
    )
    with mock.patch.object(
        jax_model_fitting, '_run_optimization_loop', opt_loop_fail
    ):
      with self.assertRaisesRegex(
          ValueError, 'Found only 1 fits that converged to the best score'
      ):
        jax_model_fitting.fit_choice_prediction_model(
            agent_fun=_agent,
            dataset=_make_dataset(),
            n_params=2,
            max_attempts_grad_descent=1,
            n_converged_to_best=2,
            score_match_eps=1e-6,
            verbose=False,
        )


if __name__ == '__main__':
  absltest.main()
