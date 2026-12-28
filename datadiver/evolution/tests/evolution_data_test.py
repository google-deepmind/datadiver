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

"""Tests for public example evaluation harness and prompts in evolution/data."""

import inspect
import os
import pathlib
from typing import Any
from unittest import mock

from absl.testing import absltest
from datadiver.evolution import prompt_parser
from datadiver.library import dataset_utils
from datadiver.library import jax_model_fitting as dd_fitting
import jax.numpy as jnp


def _resolve_data_path(rel_path: str) -> str:
  candidates = [
      os.path.join(os.path.dirname(__file__), "..", "..", rel_path),
  ]
  for candidate in candidates:
    if os.path.exists(candidate):
      return os.path.abspath(candidate)
  raise FileNotFoundError(f"Could not locate {rel_path} in {candidates}")


def _load_harness(rel_path: str) -> dict[str, Any]:
  path = _resolve_data_path(rel_path)
  with open(path, "r", encoding="utf-8") as harness_file:
    code = harness_file.read()
  namespace: dict[str, Any] = {}
  exec(compile(code, path, "exec"), namespace)  # pylint: disable=exec-used
  return namespace


class EvolutionDataTest(absltest.TestCase):

  def setUp(self):
    super().setUp()
    self.temp_dir = pathlib.Path(self.create_tempdir().full_path)
    default_dataset = dataset_utils.make_synthetic_neuro_dataset(
        n_sessions=8,
        n_trials=20,
        n_choices=2,
        n_subjects=4,
        task_type="two_armed_bandit",
        seed=42,
    )
    self.default_json_path = self.temp_dir / "example.json"
    dataset_utils.save_dataset_json(default_dataset, self.default_json_path)
    self.enter_context(
        mock.patch.dict(
            os.environ,
            {"COGNITIVE_DATASET_PATH": str(self.default_json_path)},
            clear=False,
        )
    )

  def test_example_comments(self):
    harness = _load_harness("evolution/data/example/comments.py")
    self.assertIn("agent", harness)
    self.assertIn("score_function", harness)
    params = jnp.zeros((2,))
    logits, state = harness["agent"](
        params, choice=0, reward=1, agent_state=None
    )
    self.assertEqual(logits.shape, (2,))
    self.assertTrue(jnp.issubdtype(logits.dtype, jnp.floating))
    self.assertEqual(state.shape, (3,))
    with mock.patch.object(
        dd_fitting,
        "choice_prediction_twofold_crossvalidation",
        autospec=True,
        return_value=(0.91, {}),
    ) as mock_cv:
      score_result = harness["score_function"](subject_id=0)
      self.assertEqual(score_result, {"score": 0.91})
      self.assertEqual(mock_cv.call_args.kwargs["n_params"], 2)
      passed_dataset = mock_cv.call_args.kwargs["dataset"]
      expected_output_shape = mock_cv.call_args.kwargs["expected_output_shape"]
      agent_inputs = [
          name
          for name in inspect.signature(harness["agent"]).parameters
          if name not in ("params", "agent_state")
      ]
      self.assertEqual(
          [spec.name for spec in passed_dataset.agent_signature], agent_inputs
      )
      choice_spec = next(
          spec
          for spec in passed_dataset.agent_signature
          if spec.name == "choice"
      )
      self.assertEqual((choice_spec.n_values,), expected_output_shape)

  def test_harness_scores_against_standardized_json_file(self):
    json_dataset = dataset_utils.make_synthetic_neuro_dataset(
        n_sessions=6,
        n_trials=24,
        n_choices=2,
        n_subjects=3,
        task_type="two_armed_bandit",
        seed=11,
    )
    json_path = self.temp_dir / "custom_bandit.json"
    dataset_utils.save_dataset_json(json_dataset, json_path)

    harness = _load_harness("evolution/data/example/comments.py")
    with mock.patch.dict(
        os.environ, {"COGNITIVE_DATASET_PATH": str(json_path)}, clear=False
    ):
      with mock.patch.object(
          dd_fitting,
          "choice_prediction_twofold_crossvalidation",
          autospec=True,
          return_value=(0.88, {}),
      ) as mock_cv:
        score_result = harness["score_function"](subject_id=1)
        self.assertEqual(score_result, {"score": 0.88})
        passed_dataset = mock_cv.call_args.kwargs["dataset"]
        self.assertEqual(passed_dataset.subject_ids, (1,))

  def test_prompt_configs_resolve_relative_base_prompt(self):
    for config_name in (
        "fitness_prompt_config.json",
        "complexity_prompt_config.json",
    ):
      config_path = _resolve_data_path(
          os.path.join("evolution/data/prompts", config_name)
      )
      sections, variations = prompt_parser.load_prompt(config_path)
      self.assertIn("persona", sections)
      self.assertIn("program_structure", sections)
      self.assertNotIn("4-argument signature", sections["program_structure"])
      self.assertIn("task_instruction", variations)


if __name__ == "__main__":
  absltest.main()
