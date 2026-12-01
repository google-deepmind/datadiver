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

"""Tests for datadiver.param_explorer backend modules."""

import pathlib
import textwrap

from absl.testing import absltest
from absl.testing import parameterized
from datadiver.library import neuro_dataset
from datadiver.library import types
from datadiver.param_explorer import ablations
from datadiver.param_explorer import explorer
from datadiver.param_explorer import loading
from datadiver.param_explorer import plotting
from datadiver.param_explorer import probes
from datadiver.param_explorer import transforms
from datadiver.param_explorer import unroll
import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def _toy_bandit_model(params, agent_state, choice=None, reward=None):
  alpha = jax.nn.sigmoid(params[0])
  beta = jnp.exp(params[1])
  if agent_state is None:
    return jnp.zeros(2), jnp.zeros(2)
  q_next = agent_state.at[choice].add(alpha * (reward - agent_state[choice]))
  logits = beta * q_next
  return logits, q_next


class ParamExplorerBackendTest(parameterized.TestCase):

  def test_transforms_roundtrip(self):
    prog_info = {
        'param_names': ['alpha', 'beta', 'clip_softplus'],
        'param_transforms': [
            jax.nn.sigmoid,
            jnp.exp,
            lambda x: jnp.clip(jax.nn.softplus(x), 0.1, 10.0),
        ],
    }
    raw_params = np.array([[0.0, 0.5, 1.0], [-1.0, 0.0, 2.0]])
    reparam = transforms.get_reparameterized_params(raw_params, prog_info)
    recovered = transforms.get_raw_params(reparam, prog_info)
    np.testing.assert_allclose(recovered, raw_params, atol=1e-4)

  @parameterized.parameters(
      (
          'two_armed_bandit',
          types.BehavioralChoiceDataset(
              dictionary={},
              agent_signature=(
                  types.ArgSpec('choice', n_values=2),
                  types.ArgSpec('reward', n_values=2),
              ),
              task_type='two_armed_bandit',
          ),
      ),
      (
          'novelty_bandit',
          types.BehavioralChoiceDataset(
              dictionary={},
              agent_signature=(
                  types.ArgSpec('choice', n_values=3),
                  types.ArgSpec('reward', n_values=2),
                  types.ArgSpec('novel_option', n_values=3, should_shift=False),
              ),
              task_type='novelty_bandit',
          ),
      ),
      (
          'twostep',
          types.BehavioralChoiceDataset(
              dictionary={},
              agent_signature=(
                  types.ArgSpec('choice', n_values=2),
                  types.ArgSpec('reward', dtype='float', n_values=None),
                  types.ArgSpec('outcome', n_values=2),
              ),
              task_type='twostep',
          ),
      ),
  )
  def test_probes_for_task(self, task_type, spec):
    probe_dict = probes.create_probe_sessions_for_task(task_type, n_trials=40)
    self.assertNotEmpty(probe_dict)
    first_probe = next(iter(probe_dict.values()))
    for arg in spec.agent_signature:
      self.assertIn(arg.name, first_probe)
      self.assertLen(first_probe[arg.name], 40)

  def test_unroll_compute_model_states(self):
    spec = types.BehavioralChoiceDataset(
        dictionary={},
        agent_signature=(
            types.ArgSpec('choice', n_values=2),
            types.ArgSpec('reward', n_values=2),
        ),
        task_type='two_armed_bandit',
    )
    session = probes.create_two_armed_bandit_probe_sessions(n_trials=20)[
        'Left Rewards, then Right Rewards'
    ]
    states, logits = unroll.compute_model_states(
        jax.jit(_toy_bandit_model),
        spec.agent_signature,
        params=np.array([0.0, 1.0]),
        inputs=session,
    )
    self.assertEqual(states.shape, (20, 2))
    self.assertEqual(logits.shape, (20, 2))
    self.assertTrue(np.all(np.isnan(states[0])))
    self.assertFalse(np.any(np.isnan(states[1:])))

  def test_loading_model_file_and_fits_json_roundtrip(self):
    tmp_dir = pathlib.Path(self.create_tempdir().full_path)
    model_py = tmp_dir / 'test_models.py'
    model_py.write_text(
        textwrap.dedent("""\
        import jax
        import jax.numpy as jnp

        PROGRAMS = [
            ('Baseline', 'baseline'),
        ]

        PROGRAM_INFO = {
            'baseline': {
                'param_names': ['alpha', 'beta'],
                'param_transforms': [jax.nn.sigmoid, jnp.exp],
                'state_names': ['Q_left', 'Q_right'],
            },
        }

        def baseline(params, agent_state, choice=None, reward=None):
          alpha = jax.nn.sigmoid(params[0])
          beta = jnp.exp(params[1])
          if agent_state is None:
            return jnp.zeros(2), jnp.zeros(2)
          q = agent_state.at[choice].add(alpha * (reward - agent_state[choice]))
          return beta * q, q

        def custom_user_model(params, agent_state, choice=None, reward=None):
          w = params[0]
          b = params[1]
          c = params[2]
          if agent_state is None:
            return jnp.zeros(2), jnp.zeros(1)
          next_s = agent_state * w + b * reward + c * choice
          return jnp.array([0.0, next_s[0]]), next_s
        """),
        encoding='utf-8',
    )
    loaded = loading.load_model_module_from_file(model_py)
    self.assertEqual(
        loaded.programs,
        [('Baseline', 'baseline'), ('custom_user_model', 'custom_user_model')],
    )
    self.assertIsNotNone(loaded.resolve_model_fun('baseline'))
    self.assertIsNotNone(loaded.resolve_model_fun('custom_user_model'))
    self.assertEqual(loading.infer_num_params(loaded, 'custom_user_model'), 3)
    np.testing.assert_allclose(
        loading.default_synthetic_params(loaded, 'custom_user_model'),
        np.array([[-2.0, -2.0, -2.0], [0.0, 0.0, 0.0], [2.0, 2.0, 2.0]]),
    )
    # The source is captured at load time, so later file edits do not matter.
    model_py.write_text('', encoding='utf-8')
    self.assertEqual(loading.infer_num_params(loaded, 'custom_user_model'), 3)

    fits_df = pd.DataFrame([{
        'program_name': 'baseline',
        'ref_id': 'baseline',
        'title': 'baseline',
        'agent_source': 'def baseline(params, agent_state):\n  return x + 1\n',
        'summaries': {
            0: {
                'params_full': [0.1, 0.2],
                'normalized_likelihood': 0.65,
                'train_ll_full': 12.5,
            },
            1: {'params_full': [0.9, 0.8], 'normalized_likelihood': 0.70},
            2: {'params_full': [0.3, 0.4], 'normalized_likelihood': 0.68},
        },
    }])

    fits_json = tmp_dir / 'fits.json'
    loading.save_fits_json(
        fits_json,
        fits_df,
        training_subjects_only=True,
    )
    loaded_fits = loading.load_fits_json(fits_json)
    self.assertLen(loaded_fits, 1)
    # Odd subject 1 must be excluded when training_subjects_only=True.
    summaries = loaded_fits.iloc[0]['summaries']
    self.assertEqual(sorted(summaries.keys()), [0, 2])
    params_arr = loading.get_full_data_params(summaries)
    self.assertEqual(params_arr.shape, (2, 2))
    self.assertEqual(summaries[0]['train_ll_full'], 12.5)

  def test_ablation_plot_from_summaries(self):
    df_unablated = pd.DataFrame([{
        'program_name': 'baseline',
        'ref_id': 'baseline',
        'title': 'baseline',
        'agent_source': 'def baseline(params, agent_state):\n  return x + 1\n',
        'summaries': {
            0: {'params_full': [0.1, 0.2], 'normalized_likelihood': 0.65},
            1: {'params_full': [0.9, 0.8], 'normalized_likelihood': 0.70},
            2: {'params_full': [0.3, 0.4], 'normalized_likelihood': 0.68},
        },
    }])
    df_ablated = pd.DataFrame([{
        'ref_id': 'baseline',
        'ablation_method': 'LINE',
        'ablation_id': 'ablation_1',
        'ablation_concept': None,
        'agent_source': 'def baseline(params, agent_state):\n  return x\n',
        'source_diff': None,
        'summaries': {
            0: {'normalized_likelihood': 0.60},
            1: {'normalized_likelihood': 0.69},
            2: {'normalized_likelihood': 0.62},
        },
    }])
    fig = ablations.plot_ablation_performance(
        df_unablated, df_ablated, ref_id='baseline'
    )
    self.assertIsNotNone(fig)
    plt.close(fig)

  def test_plotting_pairwise_and_timeseries(self):
    spec = types.BehavioralChoiceDataset(
        dictionary={},
        agent_signature=(
            types.ArgSpec('choice', n_values=2),
            types.ArgSpec('reward', n_values=2),
        ),
        task_type='two_armed_bandit',
    )
    prog_info = {
        'param_names': ['alpha', 'beta'],
        'param_transforms': [jax.nn.sigmoid, jnp.exp],
        'state_names': ['Q_left', 'Q_right'],
    }
    params = np.array([[0.0, 0.5], [-0.5, 1.0], [0.5, 0.2]])
    fig_pair, _ = plotting.plot_param_pairwise(params, prog_info)
    self.assertIsNotNone(fig_pair)
    plt.close(fig_pair)

    session = probes.create_two_armed_bandit_probe_sessions(n_trials=20)[
        'Left Rewards, then Right Rewards'
    ]
    fig_ts, _ = plotting.plot_synthetic_timeseries_for_spec(
        model_fun=jax.jit(_toy_bandit_model),
        spec=spec,
        params=params[0],
        session=session,
        prog_info=prog_info,
        state_ylim=(0.0, 1.0),
    )
    self.assertIsNotNone(fig_ts)
    plt.close(fig_ts)

  def test_plain_neuro_dataset_spec_fallback_in_explorer_and_plotting(self):
    plain_ds = neuro_dataset.NeuroDataset(
        dictionary={
            'choice': np.array([[0, 1, 0, 1]], dtype=int),
            'reward': np.array([[1, 0, 1, 0]], dtype=int),
        },
        task_type='two_armed_bandit',
    )
    probes_labeled = explorer.label_probe_sessions(
        'toy', probes.create_two_armed_bandit_probe_sessions(n_trials=20)
    )
    params = np.array([[0.0, 0.5], [-0.5, 1.0]])
    _, per_state_limits = explorer.precompute_explorer_axis_limits(
        model_fun=jax.jit(_toy_bandit_model),
        spec=plain_ds,
        params_avg=params,
        prog_info=None,
        sessions=probes_labeled,
        program_name='toy',
    )
    self.assertLen(per_state_limits, 2)

    first_session = next(iter(probes_labeled.values()))
    fig_ts, _ = plotting.plot_synthetic_timeseries_for_spec(
        model_fun=jax.jit(_toy_bandit_model),
        spec=plain_ds,
        params=params[0],
        session=first_session,
        prog_info=None,
        state_ylim=(0.0, 1.0),
    )
    self.assertIsNotNone(fig_ts)
    plt.close(fig_ts)


if __name__ == '__main__':
  absltest.main()
