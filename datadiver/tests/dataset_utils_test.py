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

"""Tests for datadiver.library.types and datadiver.library.dataset_utils."""

import dataclasses
import json
import os
import pathlib
from typing import Any
from absl.testing import absltest
from absl.testing import parameterized
from datadiver.library import dataset_utils
from datadiver.library import neuro_dataset
from datadiver.library import types
import jax.numpy as jnp
import numpy as np


@dataclasses.dataclass
class _CustomNeuroDataset(neuro_dataset.NeuroDataset):
  inputs: dict[str, Any] | None = None
  targets: dict[str, Any] | None = None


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
  ) -> types.BehavioralChoiceDataset:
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
      ds = types.BehavioralChoiceDataset.from_dictionary(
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
    ds = types.BehavioralChoiceDataset(
        dictionary=novel_dict,
        agent_signature=sig,
        task_type='novelty_bandit',
    )
    self.assertEqual(ds.n_arms, 3)
    self.assertEqual(ds.task_type, 'novelty_bandit')
    sliced = ds.slice(lambda x: x[:1])
    self.assertEqual(sliced.n_sessions, 1)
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
    raw_json = tmp_path.read_text(encoding='utf-8')
    self.assertNotIn('NaN', raw_json)
    self.assertIn('null', raw_json)
    self.assertNotIn('\n  ', raw_json)

    loaded = dataset_utils.load_dataset_json(tmp_path)
    self.assertIsInstance(loaded, types.BehavioralChoiceDataset)
    self.assertEqual(loaded.agent_signature, dataset.agent_signature)
    self.assertEqual(loaded.task_type, 'two_armed_bandit')
    self.assertEqual(loaded.has_subject_index, True)
    self.assertEqual(loaded.subject_ids, (0, 1))

    subj0 = loaded.get_subject(0)
    self.assertEqual(subj0.n_sessions, 2)
    self.assertEqual(subj0.n_trials, 4)
    np.testing.assert_array_equal(
        subj0.dictionary['choice'], dataset.get_subject(0).dictionary['choice']
    )
    np.testing.assert_allclose(
        subj0.dictionary['scalars'],
        dataset.get_subject(0).dictionary['scalars'],
        equal_nan=True,
    )

  def test_save_and_load_dataset_json_validation_errors(self):
    dataset = self._make_two_armed_dataset()
    tmp_dir = pathlib.Path(self.create_tempdir().full_path)

    missing_task = dataclasses.replace(dataset, task_type=None)
    with self.assertRaisesRegex(ValueError, 'task_type must be explicitly set'):
      dataset_utils.save_dataset_json(missing_task, tmp_dir / 'no_task.json')

    missing_sig = dataclasses.replace(dataset, agent_signature=())
    with self.assertRaisesRegex(
        ValueError, 'agent_signature must be explicitly set'
    ):
      dataset_utils.save_dataset_json(missing_sig, tmp_dir / 'no_sig.json')

    valid_path = tmp_dir / 'valid.json'
    dataset_utils.save_dataset_json(dataset, valid_path)
    payload = json.loads(valid_path.read_text(encoding='utf-8'))

    no_task_path = tmp_dir / 'load_no_task.json'
    no_task_payload = {k: v for k, v in payload.items() if k != 'task_type'}
    no_task_path.write_text(json.dumps(no_task_payload), encoding='utf-8')
    with self.assertRaisesRegex(ValueError, 'missing required "task_type"'):
      dataset_utils.load_dataset_json(no_task_path)

    no_sig_path = tmp_dir / 'load_no_sig.json'
    no_sig_payload = {**payload, 'agent_signature': []}
    no_sig_path.write_text(json.dumps(no_sig_payload), encoding='utf-8')
    with self.assertRaisesRegex(
        ValueError, 'missing required "agent_signature"'
    ):
      dataset_utils.load_dataset_json(no_sig_path)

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
    novel_ds = types.BehavioralChoiceDataset.from_dictionary(
        novel_dict, agent_signature=novel_sig, task_type='novelty_bandit'
    )
    self.assertIsInstance(novel_ds, types.BehavioralChoiceDataset)
    cp_novel = novel_ds.to_choice_prediction_dataset()
    # choice and reward are from t-1 ([0, 1, 2])
    # novel_option is from t ([0, 1, 0])
    np.testing.assert_array_equal(cp_novel.inputs['choice'], [[0, 1, 2]])
    np.testing.assert_array_equal(cp_novel.inputs['reward'], [[1, 0, 1]])
    np.testing.assert_array_equal(cp_novel.inputs['novel_option'], [[0, 1, 0]])
    np.testing.assert_array_equal(cp_novel.next_choice, [[1, 2, 1]])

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
    twostep_ds = types.BehavioralChoiceDataset.from_dictionary(
        twostep_dict, agent_signature=twostep_sig, task_type='twostep'
    )
    self.assertIsInstance(twostep_ds, types.BehavioralChoiceDataset)
    cp_twostep = twostep_ds.to_choice_prediction_dataset()
    np.testing.assert_array_equal(cp_twostep.inputs['outcome'], [[1, 1, 0]])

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
    new_dict = {
        **dataset.dictionary,
        'ignore': np.asarray(dataset.dictionary['ignore']).astype(np.int32),
    }
    int_ds = dataclasses.replace(dataset, dictionary=new_dict)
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

  def test_pad_and_concatenate_negative_axis(self):
    a = np.arange(6).reshape(2, 3)[:, ::-1]
    b = np.array([[8], [9], [10]])
    empty = np.empty((1, 0), dtype=a.dtype)
    actual = dataset_utils.pad_and_concatenate([a, empty, b], axis=-1)
    np.testing.assert_array_equal(
        actual, [[2, 1, 0, 8], [5, 4, 3, 9], [-1, -1, -1, 10]]
    )

  def test_pad_and_concatenate_casts_padding_before_dtype_promotion(self):
    arrays = [
        np.array([[1]], dtype=np.int32),
        np.array([[2, 3]], dtype=np.float32),
    ]
    result = dataset_utils.pad_and_concatenate(arrays, pad_value=0.5)
    self.assertEqual(result.dtype, np.result_type(*arrays))
    np.testing.assert_array_equal(result, [[1, 0], [2, 3]])

  def test_pad_and_concatenate_per_axis_constants(self):
    a = np.ones((1, 2, 1))
    b = np.zeros((2, 1, 3))
    pads = [(1, 2), (3, 4), (5, 6)]
    actual = dataset_utils.pad_and_concatenate([a, b], axis=1, pad_value=pads)
    expected = np.concatenate(
        [
            np.pad(a, [(0, 1), (0, 0), (0, 2)], constant_values=pads),
            b,
        ],
        axis=1,
    )
    np.testing.assert_array_equal(actual, expected)

  def test_merge_datasets_mismatched_trial_lengths(self):
    ds0 = dataset_utils.make_synthetic_neuro_dataset(
        n_sessions=2,
        n_trials=10,
        extra_fields=('custom_feature',),
        seed=1,
    )
    ds1 = dataset_utils.make_synthetic_neuro_dataset(
        n_sessions=2,
        n_trials=15,
        extra_fields=('custom_feature',),
        seed=2,
    )
    merged = dataset_utils.merge_datasets([ds0, ds1])
    self.assertEqual(merged.n_sessions, 4)
    self.assertEqual(merged.n_trials, 15)
    self.assertEqual(merged.dictionary['subject_id'].shape, (4,))
    pad_val = types.PADDING_VALUES['choice']
    np.testing.assert_array_equal(
        merged.dictionary['choice'][:2, 10:],
        np.full((2, 5), pad_val, dtype=int),
    )
    np.testing.assert_array_equal(
        merged.dictionary['custom_feature'][:2, 10:],
        np.full((2, 5), -1, dtype=int),
    )
    np.testing.assert_array_equal(
        merged.dictionary['choice'][:2, :10], ds0.dictionary['choice']
    )
    np.testing.assert_array_equal(
        merged.dictionary['choice'][2:], ds1.dictionary['choice']
    )

  def test_zipper_merge_datasets_unequal_session_counts(self):
    ds0 = dataset_utils.make_synthetic_neuro_dataset(
        n_sessions=3, n_trials=8, seed=1
    )
    ds1 = dataset_utils.make_synthetic_neuro_dataset(
        n_sessions=1, n_trials=8, seed=2
    )
    zipped = dataset_utils.zipper_merge_datasets(ds0, ds1)
    self.assertEqual(zipped.n_sessions, 4)
    self.assertEqual(zipped.n_trials, 8)
    np.testing.assert_array_equal(
        zipped.dictionary['choice'][0], ds0.dictionary['choice'][0]
    )
    np.testing.assert_array_equal(
        zipped.dictionary['choice'][1], ds1.dictionary['choice'][0]
    )
    np.testing.assert_array_equal(
        zipped.dictionary['choice'][2], ds0.dictionary['choice'][1]
    )
    np.testing.assert_array_equal(
        zipped.dictionary['choice'][3], ds0.dictionary['choice'][2]
    )

    # Test reverse unequal lengths (val1 longer)
    zipped_rev = dataset_utils.zipper_merge_datasets(ds1, ds0)
    self.assertEqual(zipped_rev.n_sessions, 4)
    np.testing.assert_array_equal(
        zipped_rev.dictionary['choice'][0], ds1.dictionary['choice'][0]
    )
    np.testing.assert_array_equal(
        zipped_rev.dictionary['choice'][1], ds0.dictionary['choice'][0]
    )
    np.testing.assert_array_equal(
        zipped_rev.dictionary['choice'][2], ds0.dictionary['choice'][1]
    )
    np.testing.assert_array_equal(
        zipped_rev.dictionary['choice'][3], ds0.dictionary['choice'][2]
    )

  def test_zipper_merge_datasets_mismatched_trial_lengths(self):
    ds0 = dataset_utils.make_synthetic_neuro_dataset(
        n_sessions=2,
        n_trials=6,
        extra_fields=('custom_feature',),
        seed=1,
    )
    ds1 = dataset_utils.make_synthetic_neuro_dataset(
        n_sessions=2,
        n_trials=10,
        extra_fields=('custom_feature',),
        seed=2,
    )
    ds0 = dataclasses.replace(
        ds0, dictionary={**ds0.dictionary, 'scalar_names': ['s0']}
    )
    zipped = dataset_utils.zipper_merge_datasets(ds0, ds1)
    self.assertEqual(zipped.n_sessions, 4)
    self.assertEqual(zipped.n_trials, 10)
    self.assertEqual(zipped.dictionary['scalar_names'], ['s0'])
    zipped_rev = dataset_utils.zipper_merge_datasets(ds1, ds0)
    self.assertNotIn('scalar_names', zipped_rev.dictionary)
    pad_val = types.PADDING_VALUES['choice']
    np.testing.assert_array_equal(
        zipped.dictionary['choice'][0, 6:], np.full(4, pad_val, dtype=int)
    )
    np.testing.assert_array_equal(
        zipped.dictionary['custom_feature'][0, 6:], np.full(4, -1, dtype=int)
    )
    np.testing.assert_array_equal(
        zipped.dictionary['choice'][0, :6], ds0.dictionary['choice'][0]
    )
    np.testing.assert_array_equal(
        zipped.dictionary['choice'][1], ds1.dictionary['choice'][0]
    )

  def test_padding_matrix(self):
    explicit_pad = dataset_utils.padding_matrix({
        'padding': [[0, 1, 0]],
        'ignore': [[1, 1, 1]],
    })
    np.testing.assert_array_equal(explicit_pad, [[False, True, False]])

    ignore_minus_instructed = dataset_utils.padding_matrix({
        'ignore': [[True, True, False]],
        'instructed': [[1, 0, 0]],
    })
    np.testing.assert_array_equal(
        ignore_minus_instructed, [[False, True, False]]
    )

    ignore_only = dataset_utils.padding_matrix({'ignore': [[0, 1, 0]]})
    np.testing.assert_array_equal(ignore_only, [[False, True, False]])

    self.assertIsNone(dataset_utils.padding_matrix({'choice': [[0, 1, 0]]}))

  def test_zipper_merge_lists(self):
    self.assertEqual(
        dataset_utils.zipper_merge_lists([1, 3], [2, 4]), [1, 2, 3, 4]
    )
    self.assertEqual(
        dataset_utils.zipper_merge_lists([None, 'a', 'b'], ['x']),
        [None, 'x', 'a', 'b'],
    )
    self.assertEqual(
        dataset_utils.zipper_merge_lists(['x'], ['a', 'b']),
        ['x', 'a', 'b'],
    )

  def test_insert_dummy_trial_at_start_multidimensional(self):
    arr_3d = np.ones((2, 5, 3), dtype=np.float32)
    res = dataset_utils._insert_dummy_trial_at_start(arr_3d, dummy_val=-99.0)
    self.assertEqual(res.shape, (2, 5, 3))
    np.testing.assert_array_equal(res[:, 0, :], np.full((2, 3), -99.0))
    np.testing.assert_array_equal(res[:, 1:, :], arr_3d[:, :-1, :])

    with self.assertRaisesRegex(ValueError, 'at least 2D'):
      dataset_utils._insert_dummy_trial_at_start(np.array([1, 2, 3]))

  def test_with_subject_id_preserves_subclass_dataclass_fields(self):
    plain_dataset = neuro_dataset.NeuroDataset(
        dictionary={'spikes': np.zeros((2, 4))},
        task_type='twostep',
    )
    labeled_plain = dataset_utils.with_subject_id(plain_dataset, 7)
    self.assertIs(type(labeled_plain), neuro_dataset.NeuroDataset)
    self.assertTrue(labeled_plain.has_subject_index)
    self.assertEqual(labeled_plain.task_type, 'twostep')
    np.testing.assert_array_equal(
        labeled_plain.dictionary['subject_id'], np.array([7, 7], dtype=int)
    )

    choice_dataset = types.BehavioralChoiceDataset(
        dictionary={
            'choice': np.zeros((2, 4), dtype=int),
            'reward': np.ones((2, 4), dtype=int),
        },
        agent_signature=(),
        task_type='novelty_bandit',
    )
    labeled_choice = dataset_utils.with_subject_id(choice_dataset, 3)
    self.assertIs(type(labeled_choice), types.BehavioralChoiceDataset)
    self.assertTrue(labeled_choice.has_subject_index)
    self.assertEqual(labeled_choice.agent_signature, ())
    self.assertEqual(labeled_choice.task_type, 'novelty_bandit')
    np.testing.assert_array_equal(
        labeled_choice.dictionary['subject_id'], np.array([3, 3], dtype=int)
    )

    subclass_dataset = _CustomNeuroDataset(
        dictionary={'spikes': np.zeros((2, 4))},
        inputs={'features': np.ones((2, 3))},
        targets={'labels': np.zeros((2, 3))},
    )
    labeled_subclass = dataset_utils.with_subject_id(subclass_dataset, 5)
    self.assertIs(type(labeled_subclass), _CustomNeuroDataset)
    self.assertTrue(labeled_subclass.has_subject_index)
    self.assertIs(labeled_subclass.inputs, subclass_dataset.inputs)
    self.assertIs(labeled_subclass.targets, subclass_dataset.targets)
    np.testing.assert_array_equal(
        labeled_subclass.dictionary['subject_id'], np.array([5, 5], dtype=int)
    )

  def test_merge_and_zipper_merge_preserve_plain_neuro_dataset_and_mixed(self):
    plain0 = neuro_dataset.NeuroDataset(
        dictionary={'choice': np.array([[0, 2, 1]], dtype=int)}
    )
    plain1 = neuro_dataset.NeuroDataset(
        dictionary={'choice': np.array([[2, 1, 0]], dtype=int)}
    )
    merged_plain = dataset_utils.merge_datasets([plain0, plain1])
    zipped_plain = dataset_utils.zipper_merge_datasets(plain0, plain1)
    self.assertNotIsInstance(merged_plain, types.BehavioralChoiceDataset)
    self.assertNotIsInstance(zipped_plain, types.BehavioralChoiceDataset)

    # Mixed merge where shared keys drop 'choice' falls back to NeuroDataset.
    choice_ds = types.BehavioralChoiceDataset(
        dictionary={
            'choice': np.array([[0, 1]], dtype=int),
            'spikes': np.ones((1, 2)),
        }
    )
    neural_only = neuro_dataset.NeuroDataset(
        dictionary={'spikes': np.zeros((1, 2))}
    )
    merged_mixed = dataset_utils.merge_datasets([choice_ds, neural_only])
    zipped_mixed = dataset_utils.zipper_merge_datasets(choice_ds, neural_only)
    self.assertNotIsInstance(merged_mixed, types.BehavioralChoiceDataset)
    self.assertNotIsInstance(zipped_mixed, types.BehavioralChoiceDataset)
    self.assertEqual(merged_mixed.n_sessions, 2)
    self.assertEqual(zipped_mixed.n_sessions, 2)

    single_plain_override = dataset_utils.merge_datasets(
        [plain0], task_type='twostep'
    )
    self.assertEqual(single_plain_override.task_type, 'twostep')
    override_sig = (
        types.ArgSpec(
            name='choice', dtype='int', n_values=2, should_shift=True
        ),
    )
    single_choice_override = dataset_utils.merge_datasets(
        [choice_ds],
        agent_signature=override_sig,
        task_type='two_armed_bandit',
    )
    self.assertEqual(single_choice_override.agent_signature, override_sig)
    self.assertEqual(single_choice_override.task_type, 'two_armed_bandit')

  @parameterized.named_parameters(
      dict(
          testcase_name='all',
          split='all',
          n_items=6,
          expected=[0, 1, 2, 3, 4, 5],
      ),
      dict(testcase_name='even', split='even', n_items=6, expected=[0, 2, 4]),
      dict(testcase_name='odd', split='odd', n_items=6, expected=[1, 3, 5]),
  )
  def test_get_indices_from_split(
      self, split: dataset_utils.SplitType, n_items: int, expected: list[int]
  ):
    self.assertEqual(
        dataset_utils.get_indices_from_split(split, n_items), expected
    )

  @parameterized.named_parameters(
      dict(testcase_name='unknown', split='unsupported_split'),
      dict(testcase_name='every4th', split='every4th'),
      dict(testcase_name='zero', split=0),
      dict(testcase_name='quoted', split='"even"'),
  )
  def test_get_indices_from_split_invalid_raises_value_error(self, split: Any):
    with self.assertRaisesRegex(ValueError, 'Invalid split'):
      dataset_utils.get_indices_from_split(split, 5)

  def test_get_indices_from_split_non_positive_n_items_raises(self):
    with self.assertRaisesRegex(ValueError, 'n_items must be positive'):
      dataset_utils.get_indices_from_split('all', 0)

  def test_make_synthetic_neuro_dataset_shifted_extra_fields(self):
    twostep_ds = dataset_utils.make_synthetic_neuro_dataset(
        n_sessions=2,
        n_trials=8,
        shifted_extra_fields=('outcome',),
        task_type='twostep',
        seed=3,
    )
    outcome_spec = next(
        spec for spec in twostep_ds.agent_signature if spec.name == 'outcome'
    )
    self.assertTrue(outcome_spec.should_shift)
    cp_ds = twostep_ds.to_choice_prediction_dataset()
    np.testing.assert_array_equal(
        cp_ds.inputs['outcome'], twostep_ds.dictionary['outcome'][:, :-1]
    )

  def test_load_dataset_json_single_subject(self):
    temp_dir = pathlib.Path(self.create_tempdir().full_path)
    source = dataset_utils.make_synthetic_neuro_dataset(
        n_sessions=12,
        n_trials=30,
        n_choices=2,
        n_subjects=6,
        task_type='two_armed_bandit',
        seed=7,
    )
    json_path = temp_dir / 'cohort.json'
    dataset_utils.save_dataset_json(source, json_path)

    subject_two = dataset_utils.load_dataset_json(json_path, subject_i=2)
    self.assertEqual(subject_two.subject_ids, (2,))
    self.assertEqual(subject_two.n_sessions, 2)
    np.testing.assert_array_equal(
        subject_two.dictionary['choice'],
        source.get_subject(2).dictionary['choice'],
    )
    with self.assertRaisesRegex(IndexError, 'out of range'):
      dataset_utils.load_dataset_json(json_path, subject_i=99)
    with self.assertRaisesRegex(IndexError, 'out of range'):
      dataset_utils.load_dataset_json(json_path, subject_i=-1)

    custom_dataset = neuro_dataset.BehavioralChoiceDataset(
        dictionary={
            'choice': np.zeros((4, 8), dtype=int),
            'reward': np.ones((4, 8), dtype=int),
            'subject_id': np.array([10, 10, 25, 25], dtype=int),
        },
        has_subject_index=True,
        task_type='two_armed_bandit',
    )
    non_seq_path = temp_dir / 'non_seq.json'
    dataset_utils.save_dataset_json(custom_dataset, non_seq_path)
    self.assertEqual(
        dataset_utils.load_dataset_json(non_seq_path, subject_i=1).subject_ids,
        (25,),
    )
    with self.assertRaisesRegex(IndexError, 'out of range'):
      dataset_utils.load_dataset_json(non_seq_path, subject_i=25)

  @parameterized.named_parameters(
      dict(
          testcase_name='even',
          split='even',
          max_subjects=None,
          expected_ids=(0, 2, 4),
      ),
      dict(
          testcase_name='odd',
          split='odd',
          max_subjects=None,
          expected_ids=(1, 3, 5),
      ),
      dict(
          testcase_name='capped_even',
          split='even',
          max_subjects=2,
          expected_ids=(0, 2),
      ),
      dict(
          testcase_name='capped_all',
          split=None,
          max_subjects=3,
          expected_ids=(0, 1, 2),
      ),
  )
  def test_load_dataset_json_split_and_max_subjects(
      self,
      split: dataset_utils.SplitType | None,
      max_subjects: int | None,
      expected_ids: tuple[int, ...],
  ):
    temp_dir = pathlib.Path(self.create_tempdir().full_path)
    source = dataset_utils.make_synthetic_neuro_dataset(
        n_sessions=12,
        n_trials=20,
        n_choices=2,
        n_subjects=6,
        task_type='two_armed_bandit',
        seed=7,
    )
    json_path = temp_dir / 'cohort.json'
    dataset_utils.save_dataset_json(source, json_path)

    subset = dataset_utils.load_dataset_json(
        json_path, split=split, max_subjects=max_subjects
    )
    self.assertEqual(subset.subject_ids, expected_ids)

  @parameterized.named_parameters(
      dict(testcase_name='zero', max_subjects=0),
      dict(testcase_name='negative', max_subjects=-2),
  )
  def test_load_dataset_json_non_positive_max_subjects_raises(
      self, max_subjects: int
  ):
    temp_dir = pathlib.Path(self.create_tempdir().full_path)
    source = dataset_utils.make_synthetic_neuro_dataset(
        n_sessions=4, n_trials=10, n_subjects=2, seed=7
    )
    json_path = temp_dir / 'cohort.json'
    dataset_utils.save_dataset_json(source, json_path)
    with self.assertRaisesRegex(ValueError, 'max_subjects must be positive'):
      dataset_utils.load_dataset_json(json_path, max_subjects=max_subjects)

  def test_load_dataset_json_empty_split_raises_value_error(self):
    temp_dir = pathlib.Path(self.create_tempdir().full_path)
    single_session_no_sid = neuro_dataset.BehavioralChoiceDataset(
        dictionary={
            'choice': np.zeros((1, 8), dtype=int),
            'reward': np.ones((1, 8), dtype=int),
        },
        has_subject_index=False,
        task_type='two_armed_bandit',
    )
    json_path = temp_dir / 'single_no_sid.json'
    dataset_utils.save_dataset_json(single_session_no_sid, json_path)
    with self.assertRaisesRegex(ValueError, 'selected 0 subjects'):
      dataset_utils.load_dataset_json(json_path, split='odd')

  def test_load_dataset_json_cache_and_path_errors(self):
    temp_dir = pathlib.Path(self.create_tempdir().full_path)
    with self.assertRaisesRegex(ValueError, 'non-empty path'):
      dataset_utils.load_dataset_json('   ')
    with self.assertRaisesRegex(FileNotFoundError, 'does_not_exist.json'):
      dataset_utils.load_dataset_json(temp_dir / 'does_not_exist.json')

    first_dataset = dataset_utils.make_synthetic_neuro_dataset(
        n_sessions=4, n_trials=10, n_subjects=2, seed=1
    )
    json_path = temp_dir / 'cached.json'
    dataset_utils.save_dataset_json(first_dataset, json_path)
    orig_mtime_ns = json_path.stat().st_mtime_ns

    uncached_1 = dataset_utils.load_dataset_json(json_path, use_cache=False)
    uncached_2 = dataset_utils.load_dataset_json(json_path, use_cache=False)
    self.assertIsNot(uncached_1, uncached_2)

    cached_1 = dataset_utils.load_dataset_json(json_path)
    cached_2 = dataset_utils.load_dataset_json(json_path)
    self.assertIs(cached_1, cached_2)
    with self.assertRaisesRegex(ValueError, 'read-only'):
      cached_1.dictionary['choice'][0, 0] = 99

    no_sid_dataset = neuro_dataset.BehavioralChoiceDataset(
        dictionary={
            'choice': np.zeros((2, 8), dtype=int),
            'reward': np.ones((2, 8), dtype=int),
        },
        has_subject_index=False,
        task_type='two_armed_bandit',
    )
    no_sid_path = temp_dir / 'no_sid.json'
    dataset_utils.save_dataset_json(no_sid_dataset, no_sid_path)
    sliced_view = dataset_utils.load_dataset_json(no_sid_path, subject_i=0)
    with self.assertRaisesRegex(ValueError, 'read-only'):
      sliced_view.dictionary['choice'][0, 0] = 1

    second_dataset = dataset_utils.make_synthetic_neuro_dataset(
        n_sessions=6, n_trials=10, n_subjects=3, seed=2
    )
    dataset_utils.save_dataset_json(second_dataset, json_path)
    os.utime(json_path, ns=(orig_mtime_ns, orig_mtime_ns))

    cached_3 = dataset_utils.load_dataset_json(json_path)
    self.assertIsNot(cached_1, cached_3)
    self.assertEqual(cached_3.n_subjects, 3)


if __name__ == '__main__':
  absltest.main()
