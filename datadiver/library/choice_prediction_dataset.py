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

"""ChoicePredictionDataset dataclass and dataset formatting utilities."""

from collections.abc import Mapping, Sequence
from typing import Any
import chex
import jax
import jax.numpy as jnp
import numpy as np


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


def _insert_dummy_trial_at_start(
    arr: Any, dummy_val: Any = -1, keep_shape: bool = True
) -> np.ndarray:
  """Inserts a dummy trial at the start of each session along axis 1."""
  array_nd = np.asarray(arr)
  if array_nd.ndim < 2:
    raise ValueError(
        f"Array must be at least 2D, but got {array_nd.ndim}D."
    )
  pad_width = [(0, 0)] * array_nd.ndim
  pad_width[1] = (1, 0)
  trimmed = array_nd[:, :-1] if keep_shape else array_nd
  return np.pad(
      trimmed, pad_width, mode="constant", constant_values=dummy_val
  )


def ignore_matrix(
    dictionary: Mapping[str, Any], choice_field: str = "choice"
) -> np.ndarray:
  """Computes trial-level boolean ignore mask `(n_sessions, n_trials)`.

  Marks a trial as ignored if it has a negative choice (`choices < 0`) or is
  flagged in the union of any present `'ignore'`, `'padding'`, and
  `'instructed'` (`>= 1`) masks.

  Args:
    dictionary: Session array mapping containing at least `choice_field`.
    choice_field: Key for the discrete choice array in `dictionary`.

  Returns:
    Boolean NumPy array of shape `(n_sessions, n_trials)`.

  Raises:
    ValueError: If the resulting mask shape does not match `choice_field`.
  """
  choices = np.asarray(dictionary[choice_field])
  n_sessions, n_trials = choices.shape
  ignore_mask = choices < 0
  if "ignore" in dictionary:
    ignore_mask = ignore_mask | np.asarray(dictionary["ignore"], dtype=bool)
  if "padding" in dictionary:
    ignore_mask = ignore_mask | np.asarray(dictionary["padding"], dtype=bool)
  if "instructed" in dictionary:
    instructed_mask = np.asarray(dictionary["instructed"]).astype(int) >= 1
    ignore_mask = ignore_mask | instructed_mask
  if ignore_mask.shape != (n_sessions, n_trials):
    raise ValueError(
        f"Expected ignore mask shape {(n_sessions, n_trials)}, got"
        f" {ignore_mask.shape}."
    )
  return ignore_mask


def format_data_for_next_choice_prediction(
    data_dict: Mapping[str, Any],
    input_fields: Sequence[str],
    *,
    input_fields_to_shift: Sequence[str] = (),
    choice_field: str = "choice",
    add_previous_to_input_fields_name: bool = False,
    dummy_first_trial: bool = False,
    dummy_val: Any = -1,
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
  """Formats session arrays into trial-aligned inputs and targets.

  By default (`dummy_first_trial=False`), inputs from the previous trial are
  sliced as `[:, :-1]`, whereas `next_choice`, `ignore`, and any current-trial
  context fields in `input_fields_to_shift` (e.g. `novel_option`) are sliced as
  `[:, 1:]`.

  Args:
    data_dict: Mapping of session arrays with shape `(n_sessions, n_trials,
      ...)`. Must include `choice_field`.
    input_fields: Names of fields to include in the returned `inputs` dict.
    input_fields_to_shift: Subset of `input_fields` that represent current-trial
      observations (`should_shift=False` in `ArgSpec`) and should be aligned
      with `next_choice` (`[:, 1:]`).
    choice_field: Key for the choice array in `data_dict`.
    add_previous_to_input_fields_name: Whether to prefix previous-trial input
      keys with `'previous_'`.
    dummy_first_trial: If `True`, prepends `dummy_val` at trial 0 instead of
      slicing off trial 0.
    dummy_val: Padding value used when `dummy_first_trial=True`.

  Returns:
    A tuple `(inputs, targets)` of trial-aligned NumPy arrays.

  Raises:
    ValueError: If `choice_field` is in `input_fields_to_shift` or a requested
      input field is missing from `data_dict`.
  """
  if choice_field in input_fields_to_shift:
    raise ValueError(
        f"{choice_field!r} must not be in input_fields_to_shift; predicting"
        " current choice from current choice leaks the target."
    )

  if dummy_first_trial:
    keep_at_curr_trial = lambda arr: _insert_dummy_trial_at_start(
        arr, dummy_val=dummy_val
    )
    shift_to_next_trial = np.asarray
  else:
    keep_at_curr_trial = lambda arr: np.asarray(arr)[:, :-1]
    shift_to_next_trial = lambda arr: np.asarray(arr)[:, 1:]

  unshifted_fields = set(input_fields_to_shift)
  inputs: dict[str, np.ndarray] = {}
  for field_name in input_fields:
    if field_name not in data_dict:
      raise ValueError(f"Input field {field_name!r} not found in data_dict.")
    if field_name in unshifted_fields:
      inputs[field_name] = shift_to_next_trial(data_dict[field_name])
    else:
      output_key = (
          f"previous_{field_name}"
          if add_previous_to_input_fields_name
          else field_name
      )
      inputs[output_key] = keep_at_curr_trial(data_dict[field_name])

  targets = {
      "next_choice": shift_to_next_trial(data_dict[choice_field]),
      "ignore": shift_to_next_trial(
          ignore_matrix(data_dict, choice_field=choice_field)
      ),
  }
  return inputs, targets
