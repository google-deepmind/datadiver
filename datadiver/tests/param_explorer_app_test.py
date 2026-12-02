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

"""Tests for datadiver.param_explorer interactive widget and ExplorerSession."""

import pathlib
import textwrap

from absl.testing import absltest
import datadiver
from datadiver.library import dataset_utils
from datadiver.library import types
from datadiver.param_explorer import app
from datadiver.param_explorer import explorer
from datadiver.param_explorer import loading
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


class ParamExplorerAppTest(absltest.TestCase):

  def tearDown(self):
    plt.close('all')
    super().tearDown()

  def test_round_one_sig_fig_helpers(self):
    self.assertAlmostEqual(explorer.round_down_one_sig_fig(0.0), 0.0)
    self.assertAlmostEqual(explorer.round_up_one_sig_fig(0.0), 0.0)
    self.assertAlmostEqual(explorer.round_down_one_sig_fig(0.37), 0.3)
    self.assertAlmostEqual(explorer.round_up_one_sig_fig(0.37), 0.4)
    self.assertAlmostEqual(explorer.round_down_one_sig_fig(-0.37), -0.4)
    self.assertAlmostEqual(explorer.round_up_one_sig_fig(-0.37), -0.3)

  def test_explorer_session_from_files_and_live_reload(self):
    tmp_dir = pathlib.Path(self.create_tempdir().full_path)
    rng = np.random.RandomState(42)
    sig = (
        types.ArgSpec('choice', 'int', 2, should_shift=True),
        types.ArgSpec('reward', 'int', 2, should_shift=True),
    )
    subj_0 = dataset_utils.dataset_from_dictionary(
        {
            'choice': rng.randint(0, 2, size=(2, 20)),
            'reward': rng.randint(0, 2, size=(2, 20)),
            'scalars': rng.uniform(0.2, 0.8, size=(2, 20, 2)),
            'scalar_names': ['reward_probs0', 'reward_probs1'],
        },
        agent_signature=sig,
        task_type='two_armed_bandit',
    )
    subj_2 = dataset_utils.dataset_from_dictionary(
        {
            'choice': rng.randint(0, 2, size=(2, 20)),
            'reward': rng.randint(0, 2, size=(2, 20)),
            'scalars': rng.uniform(0.2, 0.8, size=(2, 20, 2)),
            'scalar_names': ['reward_probs0', 'reward_probs1'],
        },
        agent_signature=sig,
        task_type='two_armed_bandit',
    )
    dataset = dataset_utils.merge_datasets([
        dataset_utils.with_subject_id(subj_0, 0),
        dataset_utils.with_subject_id(subj_2, 2),
    ])
    dataset_json = tmp_dir / 'sample_train.json'
    dataset_utils.save_dataset_json(dataset, dataset_json)

    model_py = tmp_dir / 'sample_models_baseline.py'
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
        """),
        encoding='utf-8',
    )

    fits_df = pd.DataFrame([{
        'program_name': 'baseline',
        'ref_id': 'baseline',
        'title': 'sample | baseline',
        'agent_source': model_py.read_text(encoding='utf-8'),
        'summaries': {
            0: {'params_full': [0.0, 0.5], 'normalized_likelihood': 0.61},
            2: {'params_full': [-0.5, 0.8], 'normalized_likelihood': 0.64},
        },
    }])
    fits_json = tmp_dir / 'sample_fits_baseline.json'
    loading.save_fits_json(fits_json, fits_df)

    session = datadiver.build_param_explorer_from_files(
        dataset_json_path=dataset_json,
        model_py_path=model_py,
        fits_json_path=fits_json,
    )
    self.assertIsInstance(session, app.ExplorerSession)
    self.assertIn('baseline', session._fitted_programs())
    ui = session.show_explorer()
    self.assertIsNotNone(ui)

    # Append a custom model to the .py file and reload it live.
    updated_code = model_py.read_text(encoding='utf-8') + textwrap.dedent("""
        def my_custom_agent(params, agent_state, choice=None, reward=None):
          decay = jax.nn.sigmoid(params[0])
          bias = params[1]
          if agent_state is None:
            return jnp.zeros(2), jnp.zeros(2)
          next_s = agent_state * decay
          next_s = next_s.at[choice].add(reward)
          return jnp.array([0.0, bias]) + next_s, next_s
    """)
    model_py.write_text(updated_code, encoding='utf-8')
    session.reload_model_file()
    prog_names = [name for _, name in session.model_module.programs]
    self.assertIn('my_custom_agent', prog_names)
    self.assertNotIn('my_custom_agent', session._fitted_programs())
    self.assertIsNotNone(session._program_dd)
    session._program_dd.value = 'my_custom_agent'
    self.assertEqual(session._program_dd.value, 'my_custom_agent')

    # Without `_models_` in its name, a new model file keeps the current fits
    # even if a JSON with the same stem exists next to it.
    other_py = tmp_dir / 'other.py'
    other_py.write_text(updated_code, encoding='utf-8')
    loading.save_fits_json(
        tmp_dir / 'other.json',
        fits_df.assign(program_name='other', ref_id='other'),
    )
    session.reload_model_file(other_py)
    self.assertIn('baseline', session._fitted_programs())
    self.assertNotIn('other', session._fitted_programs())
    self.assertIsNotNone(session._model_file_input)
    self.assertEqual(session._model_file_input.value, str(other_py))

    # A failed fits load leaves session state unchanged.
    bad_fits = tmp_dir / 'bad_fits.json'
    bad_fits.write_text('{not valid json', encoding='utf-8')
    with self.assertRaises(ValueError):
      session.reload_model_file(model_py, fits_json_path=bad_fits)
    self.assertEqual(session.model_py_path, str(other_py))

    # An explicit fits path must exist.
    with self.assertRaises(FileNotFoundError):
      session.reload_model_file(fits_json_path=tmp_dir / 'missing.json')

    # Uploading a .py file through the FileUpload widget writes it to disk and
    # loads the new model into the session.
    uploaded_src = textwrap.dedent("""\
        import jax.numpy as jnp

        def uploaded_agent(params, agent_state, choice=None, reward=None):
          del choice, reward
          if agent_state is None:
            return jnp.zeros(2), jnp.zeros(2)
          return jnp.array([params[0], -params[0]]), agent_state
        """).encode('utf-8')
    self.assertEqual(
        app._extract_uploaded_py_file({
            'dir/my_upload.py': {
                'metadata': {'name': 'my_upload.py'},
                'content': uploaded_src,
            }
        }),
        ('my_upload.py', uploaded_src),
    )
    self.assertEqual(
        app._extract_uploaded_py_file((
            {
                'name': 'path/to/my_upload.py',
                'content': memoryview(uploaded_src),
            },
        )),
        ('my_upload.py', uploaded_src),
    )
    self.assertIsNotNone(session._upload_btn)
    if isinstance(session._upload_btn.value, dict):
      session._upload_btn.set_trait(
          'value',
          {
              'my_upload.py': {
                  'metadata': {'name': 'my_upload.py'},
                  'content': uploaded_src,
              }
          },
      )
    else:
      session._upload_btn.set_trait(
          'value',
          ({'name': 'my_upload.py', 'content': memoryview(uploaded_src)},),
      )
    uploaded_path = tmp_dir / 'my_upload.py'
    self.assertTrue(uploaded_path.exists())
    self.assertEqual(session.model_py_path, str(uploaded_path))
    self.assertIn(
        'uploaded_agent',
        [name for _, name in session.model_module.programs],
    )


if __name__ == '__main__':
  absltest.main()
