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

"""Unit tests for NeuroDataset and BehavioralChoiceDataset."""

from collections.abc import Sequence
from typing import Any
from absl.testing import absltest
from absl.testing import parameterized
from datadiver.library import neuro_dataset
from datadiver.library import types
import numpy as np


# Temporary test-local helper; replaced by
# dataset_utils.make_synthetic_neuro_dataset in the next dataset_utils
# reorganization change.
def _make_synthetic_choice_dataset(
    n_sessions: int = 1,
    n_trials: int = 100,
    *,
    n_choices: int = 2,
    n_subjects: int | None = None,
    reward_type: str = "binary",
    extra_fields: Sequence[str] = (),
    seed: int = 42,
) -> neuro_dataset.BehavioralChoiceDataset:
  rng = np.random.default_rng(seed)
  choices = rng.integers(0, n_choices, size=(n_sessions, n_trials))
  if reward_type == "continuous":
    rewards = rng.uniform(0.0, 1.0, size=(n_sessions, n_trials))
  else:
    rewards = rng.integers(0, 2, size=(n_sessions, n_trials))

  if n_subjects is not None and n_subjects > 0:
    has_subject_index = True
    subject_ids = np.repeat(
        np.arange(n_subjects), int(np.ceil(n_sessions / n_subjects))
    )[:n_sessions]
  else:
    has_subject_index = False
    subject_ids = np.zeros(n_sessions, dtype=int)

  dictionary: dict[str, Any] = {
      "choice": np.array(choices, dtype=int),
      "reward": np.array(rewards),
      "ignore": np.zeros((n_sessions, n_trials), dtype=bool),
      "padding": np.zeros((n_sessions, n_trials), dtype=bool),
      "subject_id": subject_ids,
  }
  for field in extra_fields:
    dictionary[field] = rng.integers(0, 2, size=(n_sessions, n_trials))

  sig_list = [
      neuro_dataset.ArgSpec(
          name="choice", dtype="int", n_values=n_choices, should_shift=True
      ),
      neuro_dataset.ArgSpec(
          name="reward",
          dtype="float" if reward_type == "continuous" else "int",
          n_values=None if reward_type == "continuous" else 2,
          should_shift=True,
      ),
  ]
  for field in extra_fields:
    sig_list.append(
        neuro_dataset.ArgSpec(
            name=field, dtype="int", n_values=2, should_shift=True
        )
    )

  return neuro_dataset.BehavioralChoiceDataset.from_dictionary(
      dictionary=dictionary,
      agent_signature=sig_list,
      has_subject_index=has_subject_index,
  )


class NeuroDatasetTest(parameterized.TestCase):

  def test_behavioral_choice_dataset_properties(self):
    ds = _make_synthetic_choice_dataset(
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
    ds = _make_synthetic_choice_dataset(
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
    ds = _make_synthetic_choice_dataset(
        n_sessions=2, n_trials=15, n_choices=2, seed=42
    )
    cp_ds = ds.to_choice_prediction_dataset()
    self.assertEqual(cp_ds.next_choice.shape, (2, 14))
    self.assertEqual(cp_ds.next_ignore.shape, (2, 14))
    self.assertEqual(cp_ds.inputs["choice"].shape, (2, 14))
    self.assertEqual(cp_ds.inputs["reward"].shape, (2, 14))

  def test_core_types_reexports(self):
    self.assertIs(
        types.BehavioralChoiceDataset, neuro_dataset.BehavioralChoiceDataset
    )
    self.assertIs(types.PADDING_VALUES, neuro_dataset.PADDING_VALUES)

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

    custom_inputs = {"choice": np.array([[1]])}
    custom_targets = {
        "next_choice": np.array([[0]]),
        "ignore": np.array([[False]]),
    }
    inferred_ds.inputs = custom_inputs
    inferred_ds.targets = custom_targets
    self.assertIs(inferred_ds.inputs, custom_inputs)
    self.assertIs(inferred_ds.targets, custom_targets)


if __name__ == "__main__":
  absltest.main()
