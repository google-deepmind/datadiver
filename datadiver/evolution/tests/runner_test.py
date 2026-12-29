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

import asyncio
import dataclasses
import json
import os
from typing import Any
from unittest import mock

from absl.testing import absltest
from datadiver.evolution import runners_lib
from datadiver.evolution.engines.openevolve import runner


@dataclasses.dataclass
class _StubProgram:
  id: str
  code: str
  metrics: dict[str, float]
  iteration_found: int = 0
  generation: int = 0
  parent_id: str | None = None
  language: str = "python"
  metadata: dict[str, Any] = dataclasses.field(default_factory=dict)


class OpenEvolveRunnerTest(absltest.TestCase):

  def setUp(self):
    super().setUp()
    self.enter_context(mock.patch.dict(os.environ, {}, clear=False))
    self.runner = runner.OpenEvolveRunner()
    self.config = runners_lib.RunnerConfig(
        task="example/comments",
        split="even",
        api_key="test-api-key",
        max_iterations=50,
        random_seed=123,
    )

  def test_get_initial_program_path_default(self):
    path = runner.OpenEvolveRunner._get_initial_program_path(self.config)
    self.assertTrue(path.endswith("example/comments.py"))

  def test_get_initial_program_path_explicit(self):
    custom_cfg = runners_lib.RunnerConfig(
        task="example/comments",
        split="even",
        initial_program_path="/tmp/custom_model.py",
    )
    path = runner.OpenEvolveRunner._get_initial_program_path(custom_cfg)
    self.assertEqual(path, "/tmp/custom_model.py")

  def test_get_initial_program_path_uses_template_dirs(self):
    override_dir = self.create_tempdir().full_path
    custom_task_dir = os.path.join(override_dir, "custom_task")
    os.makedirs(custom_task_dir, exist_ok=True)
    custom_template = os.path.join(custom_task_dir, "comments.py")
    with open(custom_template, "w", encoding="utf-8") as template_file:
      template_file.write("# custom\n")

    custom_cfg = runners_lib.RunnerConfig(
        task="custom_task/comments",
        split="even",
    )
    with mock.patch.dict(
        os.environ, {"COGNITIVE_TEMPLATE_DIRS": override_dir}, clear=False
    ):
      resolved = runner.OpenEvolveRunner._get_initial_program_path(custom_cfg)
      self.assertEqual(resolved, os.path.abspath(custom_template))

  def test_get_controller_config_default(self):
    with mock.patch.dict(os.environ, {}, clear=True):
      ctrl_cfg = self.runner.get_controller_config(self.config)
    if runner.oe_config is not None:
      self.assertEqual(ctrl_cfg.max_iterations, 50)
      self.assertEqual(ctrl_cfg.random_seed, 123)
      self.assertEqual(ctrl_cfg.llm.temperature, 1.0)
      self.assertEqual(ctrl_cfg.llm.max_tokens, 65536)
      self.assertEqual(ctrl_cfg.llm.api_key, "test-api-key")
      self.assertEqual(ctrl_cfg.llm.models[0].api_key, "test-api-key")
      self.assertEqual(ctrl_cfg.prompt.num_top_programs, 5)
      self.assertEqual(ctrl_cfg.prompt.num_diverse_programs, 0)
      self.assertEqual(ctrl_cfg.database.population_size, 500)
      self.assertEqual(ctrl_cfg.database.num_islands, 6)
      self.assertEqual(ctrl_cfg.evaluator.timeout, 1800)
      self.assertFalse(ctrl_cfg.evaluator.cascade_evaluation)
    else:
      self.assertIsInstance(ctrl_cfg, dict)
      self.assertEqual(ctrl_cfg["max_iterations"], 50)
      self.assertEqual(ctrl_cfg["random_seed"], 123)
      self.assertEqual(ctrl_cfg["llm"]["temperature"], 1.0)
      self.assertEqual(ctrl_cfg["llm"]["max_tokens"], 65536)
      self.assertEqual(ctrl_cfg["llm"]["api_key"], "test-api-key")
      self.assertEqual(ctrl_cfg["prompt"]["num_top_programs"], 5)
      self.assertEqual(ctrl_cfg["prompt"]["num_diverse_programs"], 0)
      self.assertEqual(ctrl_cfg["database"]["population_size"], 500)
      self.assertEqual(ctrl_cfg["database"]["num_islands"], 6)
      self.assertEqual(ctrl_cfg["evaluator"]["timeout"], 1800)
      self.assertFalse(ctrl_cfg["evaluator"]["cascade_evaluation"])

  def test_get_controller_config_borg(self):
    borg_cfg = runners_lib.RunnerConfig(
        task="example/comments",
        split="even",
        api_key="borg-key",
        config_path="borg",
        max_iterations=100,
    )
    ctrl_cfg = self.runner.get_controller_config(borg_cfg)
    if runner.oe_config is not None:
      self.assertEqual(ctrl_cfg.max_iterations, 100)
      self.assertEqual(ctrl_cfg.log_level, "DEBUG")
      self.assertEqual(ctrl_cfg.evaluator.parallel_evaluations, 32)
      self.assertEqual(ctrl_cfg.llm.models[0].api_key, "borg-key")
    else:
      self.assertIsInstance(ctrl_cfg, dict)
      self.assertEqual(ctrl_cfg["max_iterations"], 100)
      self.assertEqual(ctrl_cfg["log_level"], "DEBUG")
      self.assertEqual(ctrl_cfg["evaluator"]["parallel_evaluations"], 32)
      self.assertEqual(ctrl_cfg["llm"]["api_key"], "borg-key")

  def test_get_controller_config_without_openevolve_returns_dict(self):
    borg_cfg = runners_lib.RunnerConfig(
        task="example/comments",
        split="even",
        api_key="oss-key",
        config_path="borg",
        max_iterations=75,
        random_seed=7,
    )
    with (
        mock.patch.dict(os.environ, {}, clear=True),
        mock.patch.object(runner, "oe_config", None),
    ):
      ctrl_cfg = self.runner.get_controller_config(borg_cfg)
    self.assertIsInstance(ctrl_cfg, dict)
    self.assertEqual(ctrl_cfg["max_iterations"], 75)
    self.assertEqual(ctrl_cfg["random_seed"], 7)
    self.assertEqual(ctrl_cfg["log_level"], "DEBUG")
    self.assertEqual(ctrl_cfg["evaluator"]["parallel_evaluations"], 32)
    self.assertEqual(ctrl_cfg["llm"]["api_key"], "oss-key")

  def test_prepare_prompt_template_fitness(self):
    ctrl_cfg = mock.MagicMock()
    temp_dir = self.runner._prepare_prompt_template(ctrl_cfg, self.config)
    with temp_dir:
      self.assertTrue(os.path.exists(temp_dir.name))
      sys_msg_path = os.path.join(temp_dir.name, "system_message.txt")
      diff_user_path = os.path.join(temp_dir.name, "diff_user.txt")
      rewrite_user_path = os.path.join(temp_dir.name, "full_rewrite_user.txt")
      history_path = os.path.join(temp_dir.name, "evolution_history.txt")
      top_prog_path = os.path.join(temp_dir.name, "top_program.txt")

      self.assertTrue(os.path.exists(sys_msg_path))
      self.assertTrue(os.path.exists(diff_user_path))
      self.assertTrue(os.path.exists(rewrite_user_path))
      self.assertTrue(os.path.exists(history_path))
      self.assertTrue(os.path.exists(top_prog_path))

      with open(diff_user_path, "r", encoding="utf-8") as diff_file:
        diff_content = diff_file.read()
      self.assertIn("## Prior programs", diff_content)
      self.assertIn("## Current program", diff_content)
      self.assertIn("## Task", diff_content)

  def test_prepare_prompt_template_complexity(self):
    ctrl_cfg = mock.MagicMock()
    complexity_cfg = runners_lib.RunnerConfig(
        task="example/comments",
        split="even",
        optimization_mode="complexity",
    )
    temp_dir = self.runner._prepare_prompt_template(ctrl_cfg, complexity_cfg)
    with temp_dir:
      rewrite_user_path = os.path.join(temp_dir.name, "full_rewrite_user.txt")
      with open(rewrite_user_path, "r", encoding="utf-8") as rewrite_file:
        rewrite_content = rewrite_file.read()
      self.assertIn("simplify its implementation", rewrite_content)

  def test_run_with_mock_controller_and_dataset_path(self):
    mock_program = mock.MagicMock()
    mock_program.code = "def agent(): pass"
    mock_program.metrics = {"combined_score": 0.88}

    mock_db = mock.MagicMock()
    mock_db.programs = {"p0": mock_program}
    mock_db.last_iteration = 5

    mock_ctrl = mock.MagicMock()
    mock_ctrl.database = mock_db

    async def _mock_run(checkpoint_path=None):
      del checkpoint_path
      return mock_program

    mock_ctrl.run = _mock_run

    temp_out = self.create_tempdir().full_path
    mock_oe_controller = mock.MagicMock()
    mock_oe_controller.OpenEvolve.return_value = mock_ctrl
    mock_oe_config = mock.MagicMock()

    cfg_with_dataset = dataclasses.replace(
        self.config,
        dataset_path="/tmp/standardized.json",
        optimization_mode="complexity",
        min_fitness=0.72,
    )
    with (
        mock.patch.dict(os.environ, {}, clear=False),
        mock.patch.object(runner, "oe_controller", mock_oe_controller),
        mock.patch.object(runner, "oe_config", mock_oe_config),
    ):
      results = self.runner.run(cfg_with_dataset, temp_out)
      self.assertEqual(
          os.environ.get("COGNITIVE_DATASET_PATH"), "/tmp/standardized.json"
      )
      self.assertEqual(os.environ.get("OPTIMIZATION_MODE"), "complexity")
      self.assertEqual(os.environ.get("MIN_FITNESS"), "0.72")

    self.assertIn("train_score", results)
    self.assertEqual(results["train_score"], 0.88)
    self.assertEqual(results["best_code"], "def agent(): pass")

  def test_registered_with_runners_lib(self):
    self.assertIn("openevolve", runners_lib.get_registered_engines())
    instantiated = runners_lib.create_runner("openevolve")
    self.assertIsInstance(instantiated, runner.OpenEvolveRunner)

  def test_find_latest_local_checkpoint(self):
    temp_dir = self.create_tempdir().full_path
    ckpts_dir = os.path.join(temp_dir, "checkpoints")
    os.makedirs(os.path.join(ckpts_dir, "checkpoint_5", "programs"))
    with open(
        os.path.join(ckpts_dir, "checkpoint_5", "metadata.json"),
        "w",
        encoding="utf-8",
    ) as meta_file:
      meta_file.write("{}")
    with open(
        os.path.join(ckpts_dir, "checkpoint_5", "programs", "p0.json"),
        "w",
        encoding="utf-8",
    ) as prog_file:
      prog_file.write("{}")

    os.makedirs(os.path.join(ckpts_dir, "checkpoint_25", "programs"))
    with open(
        os.path.join(ckpts_dir, "checkpoint_25", "metadata.json"),
        "w",
        encoding="utf-8",
    ) as meta_file:
      meta_file.write("{}")
    with open(
        os.path.join(ckpts_dir, "checkpoint_25", "programs", "p1.json"),
        "w",
        encoding="utf-8",
    ) as prog_file:
      prog_file.write("{}")

    os.makedirs(os.path.join(ckpts_dir, "checkpoint_35", "programs"))
    with open(
        os.path.join(ckpts_dir, "checkpoint_35", "metadata.json"),
        "w",
        encoding="utf-8",
    ) as meta_file:
      meta_file.write("{}")

    os.makedirs(os.path.join(ckpts_dir, "checkpoint_50"))

    path, iter_num = runner.OpenEvolveRunner.find_latest_local_checkpoint(
        ckpts_dir
    )
    self.assertEqual(iter_num, 25)
    self.assertIsNotNone(path)
    self.assertTrue(path.endswith("checkpoint_25"))

  def test_run_recovers_initial_program_from_trajectory_when_migrants_remain(
      self,
  ):
    migrant = _StubProgram(
        id="migrant_clone",
        code="def agent(): return 2\n",
        metrics={"combined_score": 0.91, "fit_score": 0.91},
        iteration_found=0,
        generation=4,
        parent_id=None,
        metadata={"migrant": True},
    )
    mock_db = mock.MagicMock()
    mock_db.programs = {"migrant_clone": migrant}
    mock_db.last_iteration = 10
    mock_db.shutdown_requested = False

    mock_ctrl = mock.MagicMock()
    mock_ctrl.database = mock_db

    temp_out = self.create_tempdir().full_path
    task_dir = os.path.join(temp_out, "example_comments")
    os.makedirs(task_dir, exist_ok=True)
    with open(
        os.path.join(task_dir, "trajectory.jsonl"), "w", encoding="utf-8"
    ) as traj_file:
      traj_file.write(
          json.dumps({
              "id": "true_seed_0",
              "iteration": 0,
              "generation": 0,
              "parent_id": None,
              "metrics": {"combined_score": 0.61, "fit_score": 0.61},
              "code": "def agent(): return 0\n",
          })
          + "\n"
      )

    async def _mock_run(**kwargs):
      del kwargs
      return migrant

    mock_ctrl.run = _mock_run

    mock_oe_controller = mock.MagicMock()
    mock_oe_controller.OpenEvolve.return_value = mock_ctrl
    mock_oe_config = mock.MagicMock()

    with (
        mock.patch.object(runner, "oe_controller", mock_oe_controller),
        mock.patch.object(runner, "oe_config", mock_oe_config),
    ):
      self.runner.run(self.config, temp_out)

    init_info_path = os.path.join(
        task_dir, "initial", "initial_program_info.json"
    )
    self.assertTrue(os.path.exists(init_info_path))
    with open(init_info_path, "r", encoding="utf-8") as init_file:
      saved = json.load(init_file)
    self.assertEqual(saved["id"], "true_seed_0")
    self.assertAlmostEqual(saved["metrics"]["fit_score"], 0.61)

  def test_run_interrupted_by_shutdown_signal_raises(self):
    mock_program = mock.MagicMock()
    mock_program.code = "def agent(): pass"
    mock_program.metrics = {"combined_score": 0.88}

    mock_db = mock.MagicMock()
    mock_db.programs = {"p0": mock_program}
    mock_db.last_iteration = 5
    mock_db.shutdown_requested = True

    mock_ctrl = mock.MagicMock()
    mock_ctrl.database = mock_db

    async def _mock_run(**kwargs):
      del kwargs
      return mock_program

    mock_ctrl.run = _mock_run

    temp_out = self.create_tempdir().full_path
    mock_oe_controller = mock.MagicMock()
    mock_oe_controller.OpenEvolve.return_value = mock_ctrl
    mock_oe_config = mock.MagicMock()

    with (
        mock.patch.object(runner, "oe_controller", mock_oe_controller),
        mock.patch.object(runner, "oe_config", mock_oe_config),
    ):
      with self.assertRaises(InterruptedError):
        self.runner.run(self.config, temp_out)

    marker = os.path.join(
        temp_out, "example_comments", "evolution_complete.json"
    )
    self.assertFalse(os.path.exists(marker))

  def test_run_inside_running_event_loop_raises_runtime_error(self):
    temp_out = self.create_tempdir().full_path
    mock_oe_controller = mock.MagicMock()
    mock_oe_config = mock.MagicMock()

    async def _invoke_from_loop():
      with (
          mock.patch.object(runner, "oe_controller", mock_oe_controller),
          mock.patch.object(runner, "oe_config", mock_oe_config),
      ):
        self.runner.run(self.config, temp_out)

    with self.assertRaisesRegex(RuntimeError, "running asyncio event loop"):
      asyncio.run(_invoke_from_loop())

  def test_prepare_prompt_template_fallback_avoids_unresolved_placeholder(self):
    custom_cfg_path = os.path.join(
        self.create_tempdir().full_path, "custom_prompt_config.json"
    )
    with open(custom_cfg_path, "w", encoding="utf-8") as cfg_file:
      json.dump({"focus_sentence": ["Keep it concise."]}, cfg_file)

    prompt_md_path = os.path.abspath(
        os.path.join(
            os.path.dirname(os.path.abspath(runner.__file__)),
            "..",
            "..",
            "data",
            "prompts",
            "base_prompt.md",
        )
    )
    ctrl_cfg = mock.MagicMock()
    custom_runner_cfg = dataclasses.replace(
        self.config,
        prompt_config_path=custom_cfg_path,
        prompt_md_path=prompt_md_path,
    )
    temp_dir = self.runner._prepare_prompt_template(ctrl_cfg, custom_runner_cfg)
    with temp_dir:
      task_variations = ctrl_cfg.prompt.template_variations["task_instruction"]
      self.assertLen(task_variations, 1)
      self.assertNotIn("{task_instruction}", task_variations[0])
      self.assertIn("FITNESS SCORE", task_variations[0])


if __name__ == "__main__":
  absltest.main()
