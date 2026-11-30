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

"""Tests for datadiver.library.types and datadiver.library.dataset_utils."""

import dataclasses
import pathlib
from absl.testing import absltest
from absl.testing import parameterized
from datadiver.library import dataset_utils
from datadiver.library import types
import jax.numpy as jnp
import numpy as np


_FAST_FIT_KWARGS = dict(
    n_steps_per_epoch_grad_descent=10,
    n_epochs_grad_descent=5,
    max_attempts_grad_descent=3,
    n_converged_to_best=1,
)


def _dummy_bandit_agent(
    *, choice, reward, params, agent_state, **unused_kwargs
):
  del choice, reward, unused_kwargs
  if agent_state is None:
    agent_state = jnp.zeros((2,))
  logits = jnp.array([params[0], -params[0]])
  return logits, agent_state


class DatasetUtilsTest(parameterized.TestCase):

  def _make_two_armed_dataset(
      self, label_subjects: bool = True
  ) -> types.NeuroDataset:
    """Two subjects x two sessions; unlabeled datasets merge as pooled."""
    sig = (
        types.ArgSpec(
            name='choice', dtype='int', n_values=2, should_shift=True
        ),
        types.ArgSpec(
            name='reward', dtype='int', n_values=2, should_shift=True
        ),
    )
    subjects = []
    for sid in (0, 1):
      choices = np.array([[0, 1, 1, -1], [1, 0, 1, 0]], dtype=np.int32)
      rewards = np.array([[1, 0, 1, -1], [0, 1, 1, 0]], dtype=np.int32)
      padding = choices == -1
      ignore = padding.copy()
      scalars = np.array(
          [
              [[0.2, 0.8], [0.2, 0.8], [0.2, 0.8], [np.nan, np.nan]],
              [[0.8, 0.2], [0.8, 0.2], [0.8, 0.2], [0.8, 0.2]],
          ],
          dtype=np.float32,
      )
      dictionary = {
          'choice': choices,
          'reward': rewards,
          'padding': padding,
          'ignore': ignore,
          'instructed': np.zeros_like(padding),
          'scalars': scalars,
          'scalar_names': ['reward_probs0', 'reward_probs1'],
      }
      ds = dataset_utils.dataset_from_dictionary(
          dictionary, agent_signature=sig, task_type='two_armed_bandit'
      )
      subjects.append(
          dataset_utils.with_subject_id(ds, sid) if label_subjects else ds
      )
    return dataset_utils.merge_datasets(subjects)

  def test_format_data_for_next_choice_prediction_modes(self):
    data_dict = {
        'choice': np.array([[1, 0, 1]]),
        'reward': np.array([[1, 1, 0]]),
        'novel_option': np.array([[0, 1, 0]]),
        'ignore': np.array([[0, 0, 0]]),
    }
    padded_inputs, padded_targets = (
        dataset_utils.format_data_for_next_choice_prediction(
            data_dict,
            input_fields=['choice', 'reward', 'novel_option'],
            input_fields_to_shift=['novel_option'],
            dummy_first_trial=True,
            dummy_val=0,
        )
    )
    np.testing.assert_array_equal(padded_inputs['choice'], [[0, 1, 0]])
    np.testing.assert_array_equal(padded_inputs['novel_option'], [[0, 1, 0]])
    np.testing.assert_array_equal(padded_targets['next_choice'], [[1, 0, 1]])

    unpadded_inputs, unpadded_targets = (
        dataset_utils.format_data_for_next_choice_prediction(
            data_dict,
            input_fields=['choice', 'reward', 'novel_option'],
            input_fields_to_shift=['novel_option'],
            dummy_first_trial=False,
        )
    )
    np.testing.assert_array_equal(unpadded_inputs['choice'], [[1, 0]])
    np.testing.assert_array_equal(unpadded_inputs['novel_option'], [[1, 0]])
    np.testing.assert_array_equal(unpadded_targets['next_choice'], [[0, 1]])

  def test_neuro_dataset_slice_merge_and_subject_indexing(self):
    sig = (
        types.ArgSpec('choice', 'int', 3, should_shift=True),
        types.ArgSpec('reward', 'int', 2, should_shift=True),
        types.ArgSpec('novel_option', 'int', 2, should_shift=False),
    )
    novel_dict = {
        'choice': np.array([[0, 1, 2, 1], [1, 0, 1, 2]], dtype=np.int32),
        'reward': np.array([[1, 0, 1, 0], [0, 1, 0, 1]], dtype=np.int32),
        'novel_option': np.array([[0, 0, 1, 0], [0, 1, 0, 0]], dtype=np.int32),
        'ignore': np.zeros((2, 4), dtype=bool),
    }
    sessions = [
        types.NeuroSession(
            trials=[
                types.BanditTrialWithNovelOption(
                    choice=int(novel_dict['choice'][s, t]),
                    reward=int(novel_dict['reward'][s, t]),
                    novel_option=int(novel_dict['novel_option'][s, t]),
                )
                for t in range(4)
            ]
        )
        for s in range(2)
    ]
    ds = types.NeuroDataset(
        sessions=sessions,
        dictionary=novel_dict,
        agent_signature=sig,
        task_type='novelty_bandit',
    )
    self.assertEqual(ds.n_arms, 3)
    self.assertEqual(ds.task_type, 'novelty_bandit')
    sliced = ds.slice(lambda x: x[:1])
    self.assertLen(sliced.sessions, 1)
    self.assertEqual(sliced.agent_signature, sig)
    self.assertEqual(sliced.task_type, 'novelty_bandit')

    cp_novel = sliced.to_choice_prediction_dataset()
    np.testing.assert_array_equal(cp_novel.inputs['choice'], [[0, 1, 2]])
    np.testing.assert_array_equal(cp_novel.inputs['reward'], [[1, 0, 1]])
    np.testing.assert_array_equal(cp_novel.inputs['novel_option'], [[0, 1, 0]])
    np.testing.assert_array_equal(cp_novel.next_choice, [[1, 2, 1]])

    merged = dataset_utils.merge_datasets([
        dataset_utils.with_subject_id(sliced, 0),
        dataset_utils.with_subject_id(ds.slice(lambda x: x[1:]), 2),
    ])
    self.assertTrue(merged.has_subject_index)
    self.assertEqual(merged.subject_ids, (0, 2))
    self.assertEqual(merged.n_subjects, 2)
    np.testing.assert_array_equal(
        merged.get_subject(2).dictionary['choice'], novel_dict['choice'][1:]
    )

  def test_json_round_trip_preserves_arrays_and_nans(self):
    dataset = self._make_two_armed_dataset()
    tmp_path = pathlib.Path(self.create_tempdir().full_path) / 'dataset.json'
    dataset_utils.save_dataset_json(dataset, tmp_path)
    loaded = dataset_utils.load_dataset_json(tmp_path)

    self.assertEqual(loaded.agent_signature, dataset.agent_signature)
    self.assertEqual(loaded.task_type, 'two_armed_bandit')
    self.assertEqual(loaded.has_subject_index, True)
    self.assertEqual(loaded.subject_ids, (0, 1))

    subj0 = loaded.get_subject(0)
    self.assertLen(subj0.sessions, 2)
    self.assertLen(subj0.sessions[0].trials, 3)  # 4th trial is padded
    self.assertLen(subj0.sessions[1].trials, 4)
    np.testing.assert_array_equal(
        subj0.dictionary['choice'], dataset.get_subject(0).dictionary['choice']
    )
    np.testing.assert_allclose(
        subj0.dictionary['scalars'],
        dataset.get_subject(0).dictionary['scalars'],
        equal_nan=True,
    )

  def test_novelty_bandit_and_twostep_formatting(self):
    # Novelty bandit: novel_option has should_shift=False.
    novel_sig = (
        types.ArgSpec('choice', 'int', 3, should_shift=True),
        types.ArgSpec('reward', 'int', 2, should_shift=True),
        types.ArgSpec('novel_option', 'int', 2, should_shift=False),
    )
    novel_dict = {
        'choice': np.array([[0, 1, 2, 1]], dtype=np.int32),
        'reward': np.array([[1, 0, 1, 0]], dtype=np.int32),
        'novel_option': np.array([[0, 0, 1, 0]], dtype=np.int32),
        'ignore': np.zeros((1, 4), dtype=bool),
    }
    novel_ds = dataset_utils.dataset_from_dictionary(
        novel_dict, agent_signature=novel_sig, task_type='novelty_bandit'
    )
    cp_novel = novel_ds.to_choice_prediction_dataset()
    # choice and reward are from t-1 ([0, 1, 2])
    # novel_option is from t ([0, 1, 0])
    np.testing.assert_array_equal(cp_novel.inputs['choice'], [[0, 1, 2]])
    np.testing.assert_array_equal(cp_novel.inputs['reward'], [[1, 0, 1]])
    np.testing.assert_array_equal(cp_novel.inputs['novel_option'], [[0, 1, 0]])
    np.testing.assert_array_equal(cp_novel.next_choice, [[1, 2, 1]])
    self.assertIsInstance(
        novel_ds.sessions[0].trials[0], types.BanditTrialWithNovelOption
    )

    # Two-step: outcome has should_shift=True.
    twostep_sig = (
        types.ArgSpec('choice', 'int', 2, should_shift=True),
        types.ArgSpec('reward', 'int', 2, should_shift=True),
        types.ArgSpec('outcome', 'int', 2, should_shift=True),
    )
    twostep_dict = {
        'choice': np.array([[0, 1, 0, 1]], dtype=np.int32),
        'reward': np.array([[1, 0, 1, 1]], dtype=np.int32),
        'outcome': np.array([[1, 1, 0, 1]], dtype=np.int32),
        'ignore': np.zeros((1, 4), dtype=bool),
    }
    twostep_ds = dataset_utils.dataset_from_dictionary(
        twostep_dict, agent_signature=twostep_sig, task_type='twostep'
    )
    cp_twostep = twostep_ds.to_choice_prediction_dataset()
    np.testing.assert_array_equal(cp_twostep.inputs['outcome'], [[1, 1, 0]])
    self.assertIsInstance(twostep_ds.sessions[0].trials[0], types.TwoStepTrial)

  def test_fit_dataset_subjects(self):
    dataset = self._make_two_armed_dataset()
    res = dataset_utils.fit_dataset_subjects(
        dataset,
        _dummy_bandit_agent,  # pyrefly: ignore[bad-argument-type]
        n_params=1,
        **_FAST_FIT_KWARGS,
    )
    self.assertEqual(res['subject_ids'], (0, 1))
    self.assertEqual(res['params_by_subject'].shape, (2, 1))
    self.assertEqual(res['nll_by_subject'].shape, (2,))
    self.assertEqual(res['normalized_likelihood_by_subject'].shape, (2,))
    self.assertTrue(
        np.all(np.isfinite(res['normalized_likelihood_by_subject']))
    )

  def test_fit_dataset_subjects_pooled(self):
    dataset = self._make_two_armed_dataset(label_subjects=False)
    self.assertFalse(dataset.has_subject_index)
    res = dataset_utils.fit_dataset_subjects(
        dataset,
        _dummy_bandit_agent,  # pyrefly: ignore[bad-argument-type]
        n_params=1,
        **_FAST_FIT_KWARGS,
    )
    self.assertEqual(res['subject_ids'], (0,))
    self.assertEqual(res['params_by_subject'].shape, (1, 1))

  def test_fit_dataset_subjects_subset_and_shape_override(self):
    dataset = self._make_two_armed_dataset()
    res = dataset_utils.fit_dataset_subjects(
        dataset,
        _dummy_bandit_agent,  # pyrefly: ignore[bad-argument-type]
        n_params=1,
        subject_ids=[1],
        expected_output_shape=None,
        **_FAST_FIT_KWARGS,
    )
    self.assertEqual(res['subject_ids'], (1,))
    self.assertEqual(res['params_by_subject'].shape, (1, 1))

  def test_fit_dataset_subjects_integer_ignore_mask(self):
    dataset = self._make_two_armed_dataset()
    cp_ds = dataset.to_choice_prediction_dataset()
    int_ds = dataclasses.replace(
        dataset,
        inputs={k: np.asarray(v) for k, v in cp_ds.inputs.items()},
        targets={
            'next_choice': np.asarray(cp_ds.next_choice),
            'ignore': np.asarray(cp_ds.next_ignore).astype(np.int32),
        },
    )
    res = dataset_utils.fit_dataset_subjects(
        int_ds,
        _dummy_bandit_agent,  # pyrefly: ignore[bad-argument-type]
        n_params=1,
        **_FAST_FIT_KWARGS,
    )
    self.assertTrue(
        np.all(np.isfinite(res['normalized_likelihood_by_subject']))
    )

  def test_fit_dataset_subjects_empty_raises(self):
    dataset = self._make_two_armed_dataset()
    with self.assertRaisesRegex(ValueError, 'No subjects to fit'):
      dataset_utils.fit_dataset_subjects(
          dataset,
          _dummy_bandit_agent,  # pyrefly: ignore[bad-argument-type]
          n_params=1,
          subject_ids=[],
          **_FAST_FIT_KWARGS,
      )


if __name__ == '__main__':
  absltest.main()
