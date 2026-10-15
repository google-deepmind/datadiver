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

"""Tests for evolution runner interfaces and registry."""

from unittest import mock

from absl.testing import absltest
from absl.testing import parameterized
from datadiver.evolution import constants
from datadiver.evolution import runners_lib


class _FakeRunner(runners_lib.EvolutionRunner):

  def run(
      self,
      config: runners_lib.RunnerConfig,
      output_dir: str,
  ) -> dict[str, str]:
    return {"status": "success", "task": config.task, "output_dir": output_dir}


class RunnersLibTest(parameterized.TestCase):

  @parameterized.named_parameters(
      dict(
          testcase_name="standard",
          task_str="example/comments",
          expected_dataset="example",
          expected_prompt="comments",
          expected_multisubject=False,
      ),
      dict(
          testcase_name="multisubject",
          task_str="example/comments_multisubject",
          expected_dataset="example",
          expected_prompt="comments",
          expected_multisubject=True,
      ),
  )
  def test_parse_task(
      self,
      task_str: str,
      expected_dataset: str,
      expected_prompt: str,
      expected_multisubject: bool,
  ):
    parsed = runners_lib.parse_task(task_str)
    expected = runners_lib.ParsedTask(
        dataset=expected_dataset,
        prompt=expected_prompt,
        multisubject=expected_multisubject,
    )
    self.assertEqual(parsed, expected)

  def test_parse_task_invalid_format(self):
    with self.assertRaisesRegex(
        ValueError, r"Invalid task format:.*Expected 'dataset/prompt'"
    ):
      runners_lib.parse_task("invalid_task_no_slash")

  def test_runner_config_properties(self):
    cfg = runners_lib.RunnerConfig(
        task="example/comments_multisubject",
        split="even",
    )
    self.assertEqual(cfg.dataset, "example")
    self.assertEqual(cfg.prompt, "comments")
    self.assertTrue(cfg.multisubject)
    self.assertEqual(cfg.split, "even")
    self.assertIsNone(cfg.dataset_path)
    self.assertEqual(cfg.max_restarts, 5)
    self.assertEqual(cfg.n_converged_to_best, 2)
    self.assertIsNone(cfg.timeout)

    cfg_custom = runners_lib.RunnerConfig(
        task="example/comments",
        split="odd",
        dataset_path="/tmp/dataset.json",
        max_restarts=4,
        n_converged_to_best=3,
        timeout=3600,
    )
    self.assertEqual(cfg_custom.dataset_path, "/tmp/dataset.json")
    self.assertEqual(cfg_custom.max_restarts, 4)
    self.assertEqual(cfg_custom.n_converged_to_best, 3)
    self.assertEqual(cfg_custom.timeout, 3600)

  def test_runner_config_optimization_mode(self):
    self.assertIs(runners_lib.OptimizationMode, constants.OptimizationMode)
    self.assertEqual(
        constants.DEFAULT_OPTIMIZATION_MODE,
        runners_lib.OptimizationMode.FITNESS,
    )

    cfg_default = runners_lib.RunnerConfig(task="test/task", split="even")
    self.assertEqual(
        cfg_default.optimization_mode, runners_lib.OptimizationMode.FITNESS
    )
    self.assertEqual(cfg_default.optimization_mode, "fitness")
    self.assertIsInstance(
        cfg_default.optimization_mode, runners_lib.OptimizationMode
    )

    cfg_enum = runners_lib.RunnerConfig(
        task="test/task",
        split="even",
        optimization_mode=runners_lib.OptimizationMode.COMPLEXITY,
    )
    self.assertEqual(
        cfg_enum.optimization_mode, runners_lib.OptimizationMode.COMPLEXITY
    )
    self.assertEqual(cfg_enum.optimization_mode, "complexity")

    cfg_str = runners_lib.RunnerConfig(
        task="test/task",
        split="even",
        optimization_mode="complexity",
    )
    self.assertEqual(
        cfg_str.optimization_mode, runners_lib.OptimizationMode.COMPLEXITY
    )

    with self.assertRaises(ValueError):
      runners_lib.RunnerConfig(
          task="test/task",
          split="even",
          optimization_mode="invalid_mode",
      )

  def test_runner_registry_lifecycle(self):
    with mock.patch.dict(runners_lib._runner_registry):
      runners_lib.register_runner("fake_engine", _FakeRunner)
      self.assertIn("fake_engine", runners_lib.get_registered_engines())

      runner = runners_lib.create_runner("fake_engine")
      self.assertIsInstance(runner, _FakeRunner)

      cfg = runners_lib.RunnerConfig(task="test/task", split="even")
      result = runner.run(cfg, output_dir="/tmp/test_dir")
      self.assertEqual(
          result,
          {
              "status": "success",
              "task": "test/task",
              "output_dir": "/tmp/test_dir",
          },
      )

  def test_create_runner_unregistered_raises_value_error(self):
    with self.assertRaisesRegex(
        ValueError,
        r"Unknown or unregistered evolution engine: 'unregistered_engine_xyz'",
    ):
      runners_lib.create_runner("unregistered_engine_xyz")


if __name__ == "__main__":
  absltest.main()
