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
import chex
from datadiver.library import choice_prediction_dataset
import jax.numpy as jnp
import numpy as np


class ChoicePredictionDatasetTest(parameterized.TestCase):

  def test_create_dataset_valid(self):
    inputs: dict[str, chex.Array] = {
        "choice": np.zeros((4, 20)),
        "reward": np.ones((4, 20)),
    }
    next_choice = np.ones((4, 20))
    next_ignore = np.zeros((4, 20), dtype=bool)

    dataset = choice_prediction_dataset.ChoicePredictionDataset(
        inputs=inputs,
        next_choice=next_choice,
        next_ignore=next_ignore,
    )
    self.assertIn("choice", dataset.inputs)
    self.assertIn("reward", dataset.inputs)
    np.testing.assert_array_equal(dataset.next_choice, next_choice)
    np.testing.assert_array_equal(dataset.next_ignore, next_ignore)

  def test_create_dataset_scalar_arrays(self):
    inputs: dict[str, chex.Array] = {
        "choice": jnp.array(1),
        "reward": jnp.array(0),
    }
    next_choice = jnp.array(1)
    next_ignore = jnp.array(0)

    dataset = choice_prediction_dataset.ChoicePredictionDataset(
        inputs=inputs,
        next_choice=next_choice,
        next_ignore=next_ignore,
    )
    self.assertEqual(dataset.next_choice, 1)
    self.assertEqual(dataset.next_ignore, 0)

  def test_targets_property(self):
    next_choice = np.array([1, 0, 1])
    next_ignore = np.array([False, False, True])
    inputs: dict[str, chex.Array] = {"choice": np.array([0, 1, 0])}
    dataset = choice_prediction_dataset.ChoicePredictionDataset(
        inputs=inputs,
        next_choice=next_choice,
        next_ignore=next_ignore,
    )
    targets = dataset.targets
    self.assertIsInstance(targets, dict)
    self.assertEqual(set(targets.keys()), {"next_choice", "next_ignore"})
    np.testing.assert_array_equal(targets["next_choice"], next_choice)
    np.testing.assert_array_equal(targets["next_ignore"], next_ignore)

  def test_mismatched_lengths_raise_value_error(self):
    with self.assertRaisesRegex(ValueError, "next_ignore has length 2"):
      choice_prediction_dataset.ChoicePredictionDataset(
          inputs={"choice": np.zeros((3,))},  # pyrefly: ignore[bad-argument-type]
          next_choice=np.zeros((3,)),
          next_ignore=np.zeros((2,)),
      )

    with self.assertRaisesRegex(
        ValueError, "inputs\\['choice'\\] has length 4"
    ):
      choice_prediction_dataset.ChoicePredictionDataset(
          inputs={"choice": np.zeros((4,))},  # pyrefly: ignore[bad-argument-type]
          next_choice=np.zeros((3,)),
          next_ignore=np.zeros((3,)),
      )

  def test_make_choice_prediction_dataset_with_context_fields(self):
    data_dict: dict[str, chex.Array] = {
        "choice": jnp.array([[1.0, 2.0, 3.0]]),
        "reward": jnp.array([[0.5, 1.0, 0.0]]),
        "stimulus": jnp.array([[10.0, 20.0, 30.0]]),
        "ignore": jnp.array([[False, False, False]]),
    }
    dataset = choice_prediction_dataset.make_choice_prediction_dataset(
        data_dict=data_dict,
        input_fields=["choice", "reward", "stimulus"],
        choice_field="choice",
        reward_field="reward",
        ignore_field="ignore",
    )

    # Choice and reward should be right-shifted by 1 with 0 prepended.
    np.testing.assert_array_equal(
        dataset.inputs["choice"], np.array([[0.0, 1.0, 2.0]])
    )
    np.testing.assert_array_equal(
        dataset.inputs["reward"], np.array([[0.0, 0.5, 1.0]])
    )
    # Context field (stimulus) should NOT be shifted.
    np.testing.assert_array_equal(
        dataset.inputs["stimulus"], np.array([[10.0, 20.0, 30.0]])
    )
    # Target choice and ignore.
    np.testing.assert_array_equal(dataset.next_choice, data_dict["choice"])
    np.testing.assert_array_equal(dataset.next_ignore, data_dict["ignore"])

  def test_split_choice_prediction_dataset(self):
    raw_choice = np.arange(8).reshape(4, 2)
    inputs: dict[str, chex.Array] = {"choice": raw_choice}
    next_choice = np.array([0, 1, 0, 1])
    next_ignore = np.zeros(4, dtype=bool)
    dataset = choice_prediction_dataset.ChoicePredictionDataset(
        inputs=inputs,
        next_choice=next_choice,
        next_ignore=next_ignore,
    )

    d0, d1 = choice_prediction_dataset.split_choice_prediction_dataset(dataset)
    np.testing.assert_array_equal(d0.next_choice, np.array([0, 0]))
    np.testing.assert_array_equal(d1.next_choice, np.array([1, 1]))
    np.testing.assert_array_equal(d0.inputs["choice"], raw_choice[::2])
    np.testing.assert_array_equal(d1.inputs["choice"], raw_choice[1::2])

  def test_split_choice_prediction_dataset_duck_typing(self):
    inputs: dict[str, chex.Array] = {"choice": np.arange(4).reshape(2, 2)}
    underlying = choice_prediction_dataset.ChoicePredictionDataset(
        inputs=inputs,
        next_choice=np.array([0, 1]),
        next_ignore=np.zeros(2, dtype=bool),
    )

    class DuckDataset:

      def to_choice_prediction_dataset(
          self,
      ) -> choice_prediction_dataset.ChoicePredictionDataset:
        return underlying

    d0, d1 = choice_prediction_dataset.split_choice_prediction_dataset(
        DuckDataset()
    )
    self.assertEqual(d0.next_choice.shape[0], 1)
    self.assertEqual(d1.next_choice.shape[0], 1)

  def test_ignore_matrix_combines_negative_choices_and_masks(self):
    dictionary = {
        "choice": np.array([[0, 1, -1, 0]]),
        "padding": np.array([[False, False, True, False]]),
        "instructed": np.array([[0, 1, 0, 0]]),
    }
    mask = choice_prediction_dataset.ignore_matrix(dictionary)
    np.testing.assert_array_equal(
        mask, np.array([[False, True, True, False]])
    )

  def test_format_data_for_next_choice_prediction(self):
    data_dict = {
        "choice": np.array([[1, 0, 1]]),
        "reward": np.array([[1, 1, 0]]),
        "novel_option": np.array([[0, 1, 0]]),
        "ignore": np.array([[False, False, False]]),
    }
    inputs, targets = (
        choice_prediction_dataset.format_data_for_next_choice_prediction(
            data_dict,
            input_fields=["choice", "reward", "novel_option"],
            input_fields_to_shift=["novel_option"],
            dummy_first_trial=False,
        )
    )
    np.testing.assert_array_equal(inputs["choice"], [[1, 0]])
    np.testing.assert_array_equal(inputs["novel_option"], [[1, 0]])
    np.testing.assert_array_equal(targets["next_choice"], [[0, 1]])
    np.testing.assert_array_equal(targets["ignore"], [[False, False]])

    with self.assertRaisesRegex(ValueError, "leaks the target"):
      choice_prediction_dataset.format_data_for_next_choice_prediction(
          data_dict,
          input_fields=["choice"],
          input_fields_to_shift=["choice"],
      )


if __name__ == "__main__":
  absltest.main()
