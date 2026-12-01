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

"""Unit tests for NeuroDataset and BehavioralChoiceDataset."""

import dataclasses

from absl.testing import absltest
from absl.testing import parameterized
from datadiver.library import dataset_utils
from datadiver.library import neuro_dataset
from datadiver.library import types
import numpy as np


class NeuroDatasetTest(parameterized.TestCase):

  def test_make_synthetic_neuro_dataset(self):
    ds = dataset_utils.make_synthetic_neuro_dataset(
        n_sessions=4,
        n_trials=20,
        n_choices=3,
        n_subjects=2,
        reward_type="binary",
        extra_fields=["novel_option"],
        seed=123,
    )
    self.assertIsInstance(ds, neuro_dataset.BehavioralChoiceDataset)
    self.assertIsInstance(ds, neuro_dataset.NeuroDataset)
    self.assertEqual(ds.n_sessions, 4)
    self.assertEqual(ds.n_trials, 20)
    self.assertEqual(ds.n_subjects, 2)
    self.assertEqual(ds.subject_ids, (0, 1))
    self.assertEqual(ds.n_arms, 3)

    # Duck-typing ChoicePredictionDataset interface
    self.assertIn("choice", ds.inputs)
    self.assertIn("reward", ds.inputs)
    self.assertIn("novel_option", ds.inputs)
    self.assertEqual(ds.next_choice.shape, (4, 19))
    self.assertEqual(ds.next_ignore.shape, (4, 19))
    self.assertEqual(ds.targets["next_choice"].shape, (4, 19))

  def test_generic_neuro_dataset(self):
    generic_dict = {
        "spikes": np.zeros((3, 20)),
        "stimulus": np.ones((3, 20)),
    }
    ds = neuro_dataset.NeuroDataset(dictionary=generic_dict)
    self.assertIsInstance(ds, neuro_dataset.NeuroDataset)
    self.assertNotIsInstance(ds, neuro_dataset.BehavioralChoiceDataset)
    self.assertEqual(ds.n_sessions, 3)
    self.assertEqual(ds.n_trials, 20)
    self.assertEqual(ds.n_subjects, 3)
    self.assertEqual(ds.subject_ids, (0, 1, 2))
    with self.assertRaises(KeyError):
      ds.get_subject(99)

    sliced = ds.slice(lambda x: x[:2])
    self.assertEqual(sliced.n_sessions, 2)
    self.assertEqual(sliced.n_trials, 20)
    self.assertIsInstance(sliced, neuro_dataset.NeuroDataset)
    self.assertNotIsInstance(sliced, neuro_dataset.BehavioralChoiceDataset)

    subj1 = ds.get_subject(1)
    self.assertEqual(subj1.n_sessions, 1)
    self.assertEqual(subj1.subject_ids, (1,))

    filtered = ds.filter_by_subjects([0, 2])
    self.assertEqual(filtered.n_sessions, 2)
    self.assertEqual(filtered.subject_ids, (0, 2))

    merged = dataset_utils.merge_datasets([subj1, filtered])
    self.assertEqual(merged.n_sessions, 3)
    self.assertNotIsInstance(merged, neuro_dataset.BehavioralChoiceDataset)

    self.assertFalse(hasattr(ds, "n_arms"))
    self.assertFalse(hasattr(ds, "agent_signature"))
    self.assertFalse(hasattr(ds, "to_choice_prediction_dataset"))
    self.assertFalse(hasattr(ds, "as_behavioral_choice_dataset"))
    with self.assertRaisesRegex(ValueError, "requires a 'choice' field"):
      neuro_dataset.BehavioralChoiceDataset(dictionary=ds.dictionary)

  def test_behavioral_choice_dataset_validation(self):
    # Non-empty dictionary without choice must raise ValueError
    with self.assertRaisesRegex(ValueError, "requires a 'choice' field"):
      neuro_dataset.BehavioralChoiceDataset(
          dictionary={"spikes": np.zeros((2, 10))}
      )

    # Empty dictionary (spec object) succeeds
    empty_spec = neuro_dataset.BehavioralChoiceDataset(
        dictionary={},
        agent_signature=(
            neuro_dataset.ArgSpec("choice", n_values=2),
            neuro_dataset.ArgSpec("reward", n_values=2),
        ),
    )
    self.assertEqual(empty_spec.n_arms, 2)
    self.assertEqual(empty_spec.n_sessions, 0)

    # Valid choice dataset succeeds
    choice_dict = {
        "choice": np.zeros((2, 10), dtype=int),
        "reward": np.ones((2, 10), dtype=int),
    }
    b_ds = neuro_dataset.BehavioralChoiceDataset(dictionary=choice_dict)
    self.assertEqual(b_ds.n_sessions, 2)
    self.assertEqual(b_ds.n_arms, 2)

  def test_from_dictionary_classmethods(self):
    choice_dict = {
        "choice": np.zeros((2, 10), dtype=int),
        "reward": np.ones((2, 10), dtype=int),
    }
    b_ds = neuro_dataset.BehavioralChoiceDataset.from_dictionary(
        choice_dict, task_type="two_armed_bandit"
    )
    self.assertIsInstance(b_ds, neuro_dataset.BehavioralChoiceDataset)
    self.assertEqual(b_ds.n_sessions, 2)
    self.assertEqual(b_ds.task_type, "two_armed_bandit")

    # Generic NeuroDataset.from_dictionary
    generic_dict = {"spikes": np.zeros((2, 10))}
    n_ds = neuro_dataset.NeuroDataset.from_dictionary(generic_dict)
    self.assertIsInstance(n_ds, neuro_dataset.NeuroDataset)
    self.assertNotIsInstance(n_ds, neuro_dataset.BehavioralChoiceDataset)
    self.assertEqual(n_ds.n_sessions, 2)

  def test_direct_construction_from_neuro_dataset(self):
    choice_dict = {
        "choice": np.zeros((2, 10), dtype=int),
        "reward": np.ones((2, 10), dtype=int),
    }
    generic_ds = neuro_dataset.NeuroDataset(dictionary=choice_dict)
    self.assertNotIsInstance(generic_ds, neuro_dataset.BehavioralChoiceDataset)
    b_ds = neuro_dataset.BehavioralChoiceDataset(
        dictionary=generic_ds.dictionary,
        has_subject_index=generic_ds.has_subject_index,
        task_type=generic_ds.task_type,
    )
    self.assertIsInstance(b_ds, neuro_dataset.BehavioralChoiceDataset)
    self.assertEqual(b_ds.n_arms, 2)
    cp_ds = b_ds.to_choice_prediction_dataset()
    self.assertEqual(cp_ds.next_choice.shape, (2, 9))

  def test_get_subject_and_filter(self):
    ds = dataset_utils.make_synthetic_neuro_dataset(
        n_sessions=6,
        n_trials=10,
        n_subjects=3,
        seed=0,
    )
    subj1 = ds.get_subject(1)
    self.assertEqual(subj1.n_sessions, 2)
    self.assertEqual(subj1.subject_ids, (1,))
    np.testing.assert_array_equal(
        subj1.dictionary["subject_id"], np.array([1, 1])
    )

    filtered = ds.filter_by_subjects([0, 2])
    self.assertEqual(filtered.n_sessions, 4)
    self.assertEqual(filtered.subject_ids, (0, 2))

    with self.assertRaises(KeyError):
      ds.get_subject(99)

  def test_to_choice_prediction_dataset(self):
    ds = dataset_utils.make_synthetic_neuro_dataset(
        n_sessions=2, n_trials=15, n_choices=2, seed=42
    )
    cp_ds = ds.to_choice_prediction_dataset()
    self.assertEqual(cp_ds.next_choice.shape, (2, 14))
    self.assertEqual(cp_ds.next_ignore.shape, (2, 14))
    self.assertEqual(cp_ds.inputs["choice"].shape, (2, 14))
    self.assertEqual(cp_ds.inputs["reward"].shape, (2, 14))

  def test_merge_and_zipper_merge(self):
    ds0 = dataset_utils.make_synthetic_neuro_dataset(
        n_sessions=2, n_trials=10, seed=1
    )
    ds1 = dataset_utils.make_synthetic_neuro_dataset(
        n_sessions=2, n_trials=10, seed=2
    )

    merged = dataset_utils.merge_datasets([ds0, ds1])
    self.assertEqual(merged.n_sessions, 4)
    self.assertEqual(merged.n_trials, 10)

    zipped = dataset_utils.zipper_merge_datasets(ds0, ds1)
    self.assertEqual(zipped.n_sessions, 4)
    self.assertEqual(zipped.n_trials, 10)

  def test_json_round_trip(self):
    ds = dataset_utils.make_synthetic_neuro_dataset(
        n_sessions=2,
        n_trials=10,
        n_subjects=2,
        extra_fields=["outcome"],
        seed=42,
    )
    tmp_path = self.create_tempdir().full_path + "/test_dataset.json"
    dataset_utils.save_dataset_json(ds, tmp_path)
    loaded = dataset_utils.load_dataset_json(tmp_path)

    self.assertEqual(loaded.n_sessions, 2)
    self.assertEqual(loaded.n_trials, 10)
    self.assertEqual(loaded.subject_ids, (0, 1))
    np.testing.assert_array_equal(
        loaded.dictionary["choice"], ds.dictionary["choice"]
    )
    np.testing.assert_array_equal(
        loaded.dictionary["reward"], ds.dictionary["reward"]
    )
    np.testing.assert_array_equal(
        loaded.dictionary["outcome"], ds.dictionary["outcome"]
    )

  def test_core_types_reexports(self):
    self.assertIs(types.NeuroDataset, neuro_dataset.NeuroDataset)
    self.assertIs(
        types.BehavioralChoiceDataset, neuro_dataset.BehavioralChoiceDataset
    )
    self.assertIs(types.PADDING_VALUES, neuro_dataset.PADDING_VALUES)

  def test_neuro_dataset_excludes_sessions_inputs_and_targets(self):
    dataset = neuro_dataset.NeuroDataset(
        dictionary={
            "spikes": np.zeros((3, 4)),
            "subject_id": np.array([[0], [1], [0]], dtype=int),
        },
        has_subject_index=True,
        task_type="twostep",
    )
    field_names = [
        field.name for field in dataclasses.fields(neuro_dataset.NeuroDataset)
    ]
    self.assertEqual(
        field_names, ["dictionary", "has_subject_index", "task_type"]
    )
    self.assertFalse(hasattr(dataset, "sessions"))
    self.assertFalse(hasattr(dataset, "inputs"))
    self.assertFalse(hasattr(dataset, "targets"))

    sliced_dataset = dataset.slice(lambda array: array[:2])
    self.assertEqual(sliced_dataset.n_sessions, 2)
    self.assertTrue(sliced_dataset.has_subject_index)
    self.assertEqual(sliced_dataset.task_type, "twostep")

  def test_behavioral_choice_dataset_slice_and_readonly_properties(self):
    choice_dataset = neuro_dataset.BehavioralChoiceDataset(
        dictionary={
            "choice": np.array([[0, 0], [0, 0]], dtype=int),
            "reward": np.array([[1, 0], [0, 1]], dtype=int),
        },
        agent_signature=(),
        has_subject_index=True,
        task_type="novelty_bandit",
    )
    self.assertFalse(hasattr(choice_dataset, "sessions"))
    self.assertEqual(choice_dataset.n_arms, 3)

    sliced_dataset = choice_dataset.slice(lambda array: array[1:])
    self.assertEqual(sliced_dataset.n_sessions, 1)
    self.assertEqual(sliced_dataset.agent_signature, ())
    self.assertTrue(sliced_dataset.has_subject_index)
    self.assertEqual(sliced_dataset.task_type, "novelty_bandit")
    np.testing.assert_array_equal(
        sliced_dataset.inputs["choice"], np.array([[0]])
    )
    np.testing.assert_array_equal(
        sliced_dataset.targets["next_choice"], np.array([[0]])
    )

    self.assertIsNone(neuro_dataset.BehavioralChoiceDataset.inputs.fset)
    self.assertIsNone(neuro_dataset.BehavioralChoiceDataset.targets.fset)
    with self.assertRaisesRegex(
        AttributeError, "can't set attribute|no setter"
    ):
      setattr(choice_dataset, "inputs", {"choice": np.array([[1]])})
    with self.assertRaisesRegex(
        AttributeError, "can't set attribute|no setter"
    ):
      setattr(choice_dataset, "targets", {"next_choice": np.array([[0]])})

  def test_padding_values_defaults(self):
    self.assertEqual(
        neuro_dataset.PADDING_VALUES,
        {
            "choice": -1,
            "reward": -1,
            "outcome": -1,
            "novel_option": -1,
            "instructed": False,
            "is_novel": -1,
            "state": -1,
            "subject_id": -1,
            "ignore": True,
            "padding": True,
            "scalars": -1.0,
            "payouts": -1,
        },
    )

  def test_arg_spec_and_task_type_validation(self):
    with self.assertRaisesRegex(
        ValueError, "n_values is only supported for integer arguments"
    ):
      neuro_dataset.ArgSpec(name="reward", dtype="float", n_values=2)

    spec = neuro_dataset.ArgSpec(
        name="novel_option", dtype="int", n_values=2, should_shift=False
    )
    self.assertEqual(neuro_dataset.ArgSpec.from_dict(spec.to_dict()), spec)

    self.assertEqual(
        neuro_dataset.to_task_type("novelty_bandit"), "novelty_bandit"
    )
    with self.assertRaisesRegex(ValueError, "Unknown task_type"):
      neuro_dataset.to_task_type("invalid_task")

  def test_n_arms_and_choice_prediction_fallbacks(self):
    empty_neuro = neuro_dataset.NeuroDataset(dictionary={})
    self.assertEqual(empty_neuro.n_sessions, 0)
    self.assertEqual(empty_neuro.n_trials, 0)

    inferred_ds = neuro_dataset.BehavioralChoiceDataset(
        dictionary={"choice": np.array([[0, 3, 1]], dtype=int)},
        agent_signature=(),
    )
    self.assertEqual(inferred_ds.n_arms, 4)
    cp_choice_only = inferred_ds.to_choice_prediction_dataset()
    self.assertEqual(list(cp_choice_only.inputs.keys()), ["choice"])

    all_padded_novelty = neuro_dataset.BehavioralChoiceDataset(
        dictionary={
            "choice": np.array([[-1, -1]], dtype=int),
            "reward": np.array([[-1, -1]], dtype=int),
        },
        agent_signature=(),
        task_type="novelty_bandit",
    )
    self.assertEqual(all_padded_novelty.n_arms, 3)
    cp_with_reward = all_padded_novelty.to_choice_prediction_dataset()
    self.assertCountEqual(cp_with_reward.inputs.keys(), ["choice", "reward"])

    all_padded_bandit = neuro_dataset.BehavioralChoiceDataset(
        dictionary={"choice": np.array([[-1, -1]], dtype=int)},
        agent_signature=(),
        task_type="two_armed_bandit",
    )
    self.assertEqual(all_padded_bandit.n_arms, 2)

  def test_dataclass_replace_and_asdict(self):
    empty_dict: dict[str, np.ndarray] = {}
    empty_spec = neuro_dataset.BehavioralChoiceDataset(dictionary=empty_dict)
    self.assertEmpty(empty_dict)
    replaced_empty = dataclasses.replace(
        empty_spec, task_type="two_armed_bandit"
    )
    self.assertEqual(replaced_empty.task_type, "two_armed_bandit")

    choice_dict = {
        "choice": np.array([[0, 1, 0, 1]], dtype=int),
        "reward": np.array([[1, 0, 1, 0]], dtype=int),
    }
    b_ds = neuro_dataset.BehavioralChoiceDataset.from_dictionary(choice_dict)
    _ = b_ds.inputs

    # Replace dictionary with new choices.
    new_choice_dict = {
        "choice": np.array([[1, 1, 1, 1]], dtype=int),
        "reward": np.array([[0, 0, 0, 0]], dtype=int),
    }
    replaced = dataclasses.replace(b_ds, dictionary=new_choice_dict)
    # Replaced dataset must reflect the new dictionary on its inputs property.
    np.testing.assert_array_equal(
        replaced.inputs["choice"], np.array([[1, 1, 1]])
    )

    # asdict must succeed without evaluating properties as fields.
    ds_dict = dataclasses.asdict(b_ds)
    self.assertNotIn("inputs", ds_dict)
    self.assertNotIn("targets", ds_dict)
    self.assertIn("dictionary", ds_dict)


if __name__ == "__main__":
  absltest.main()
