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

"""ChoicePredictionDataset dataclass and dataset formatting utilities."""

from collections.abc import Sequence
from typing import Any
import chex
import jax
import jax.numpy as jnp


@chex.dataclass
class ChoicePredictionDataset:
  """Structured dataset for choice prediction.

  Attributes:
    inputs: Dictionary of inputs to the agent.
    next_choice: Array representing the target choices to predict.
    next_ignore: Binary mask array indicating which trials to ignore in loss.
  """

  inputs: dict[str, chex.Array]
  next_choice: chex.Array
  next_ignore: chex.Array

  def __post_init__(self):
    choice_length = self.next_choice.shape[0] if self.next_choice.shape else 1
    ignore_length = (
        self.next_ignore.shape[0] if self.next_ignore.shape else 1
    )
    if ignore_length != choice_length:
      raise ValueError(
          "All arrays in ChoicePredictionDataset must have the same length"
          f" (first dimension). next_choice has length {choice_length}, but"
          f" next_ignore has length {ignore_length}."
      )
    for k, v in self.inputs.items():
      v_length = v.shape[0] if v.shape else 1
      if v_length != choice_length:
        raise ValueError(
            "All arrays in ChoicePredictionDataset must have the same length"
            f" (first dimension). next_choice has length {choice_length}, but"
            f" inputs['{k}'] has length {v_length}."
        )

  @property
  def targets(self) -> dict[str, chex.Array]:
    """Returns targets dictionary for model fitting/evaluation."""
    return {"next_choice": self.next_choice, "next_ignore": self.next_ignore}


def make_choice_prediction_dataset(
    data_dict: dict[str, chex.Array],
    input_fields: Sequence[str],
    *,
    choice_field: str = "choice",
    reward_field: str = "reward",
    ignore_field: str = "ignore",
) -> ChoicePredictionDataset:
  """Formats data dictionary to ChoicePredictionDataset format."""
  inputs = {k: data_dict[k] for k in input_fields}
  next_choice = data_dict[choice_field]
  next_ignore = data_dict[ignore_field]

  # Shift inputs by one trial so they represent past trial data.
  shifted_inputs = {}
  for k, v in inputs.items():
    if k == choice_field or k == reward_field:
      # Pad first trial with 0.
      padded_v = jnp.pad(
          v[:, :-1],  # pyrefly: ignore[bad-index]
          ((0, 0), (1, 0)),
          mode="constant",
          constant_values=0,
      )
      shifted_inputs[k] = padded_v
    else:
      # Do not shift context fields (e.g. stimulus info).
      shifted_inputs[k] = v

  return ChoicePredictionDataset(
      inputs=shifted_inputs,
      next_choice=next_choice,
      next_ignore=next_ignore,
  )


def split_choice_prediction_dataset(
    dataset: Any,
) -> tuple[ChoicePredictionDataset, ChoicePredictionDataset]:
  """Splits ChoicePredictionDataset into even and odd sessions."""
  if hasattr(dataset, "to_choice_prediction_dataset"):
    dataset = dataset.to_choice_prediction_dataset()
  dataset0 = ChoicePredictionDataset(
      inputs=jax.tree_util.tree_map(lambda x: x[::2], dataset.inputs),
      next_choice=dataset.next_choice[::2],  # pyrefly: ignore[bad-index]
      next_ignore=dataset.next_ignore[::2],  # pyrefly: ignore[bad-index]
  )
  dataset1 = ChoicePredictionDataset(
      inputs=jax.tree_util.tree_map(lambda x: x[1::2], dataset.inputs),
      next_choice=dataset.next_choice[1::2],  # pyrefly: ignore[bad-index]
      next_ignore=dataset.next_ignore[1::2],  # pyrefly: ignore[bad-index]
  )
  return dataset0, dataset1
