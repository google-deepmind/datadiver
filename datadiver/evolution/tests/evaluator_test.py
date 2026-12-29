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

import inspect
import linecache
import os
import pathlib
import threading
from typing import Any
from unittest import mock

from absl.testing import absltest
from datadiver.evolution import evolution_utils
from datadiver.evolution.engines.openevolve import evaluator
from datadiver.library import dataset_utils

try:
  from datadiver.evolution import evaluation_server  # pylint: disable=g-import-not-at-top
except ImportError:
  evaluation_server = None


class EvaluatorTest(absltest.TestCase):

  def setUp(self):
    super().setUp()
    evaluator._HARNESS_CACHE.clear()
    self.temp_dir = pathlib.Path(self.create_tempdir().full_path)
    default_dataset = dataset_utils.make_synthetic_neuro_dataset(
        n_sessions=20,
        n_trials=40,
        n_choices=2,
        n_subjects=10,
        task_type="two_armed_bandit",
        seed=42,
    )
    self.default_json_path = self.temp_dir / "example.json"
    dataset_utils.save_dataset_json(default_dataset, self.default_json_path)
    self.enter_context(
        mock.patch.dict(
            os.environ,
            {
                "COGNITIVE_DATASET": "example",
                "COGNITIVE_PROMPT": "comments",
                "COGNITIVE_SPLIT": "even",
                "COGNITIVE_MULTISUBJECT": "False",
                "COGNITIVE_MAX_SUBJECTS": "1",
                "COGNITIVE_MAX_RESTARTS": "1",
                "COGNITIVE_DATASET_PATH": str(self.default_json_path),
            },
            clear=False,
        )
    )
    self.server = None
    self.target = None
    if evaluation_server is not None:
      self.server, port = evaluation_server.create_server(
          port=0,
          num_workers=2,
          use_loas2=False,
      )
      self.server.start()
      self.target = f"127.0.0.1:{port}"

    self.test_code = """
def score_function(subject_id):
  return {"score": 0.84}
"""
    self.program_path = str(self.temp_dir / "model.py")
    with open(self.program_path, "w", encoding="utf-8") as model_file:
      model_file.write(self.test_code)

  def tearDown(self):
    if self.server is not None:
      self.server.stop(grace=None)
    super().tearDown()

  def test_evaluate_local_mode(self):
    os.environ.pop("EVALUATION_SERVER_TARGET", None)
    os.environ.pop("EVALUATOR_BNS", None)

    with mock.patch.object(
        evaluator, "_get_trusted_harness_code", return_value=""
    ):
      metrics = evaluator.evaluate(self.program_path)
    self.assertIn("combined_score", metrics)
    self.assertAlmostEqual(metrics["combined_score"], 0.84, places=2)
    self.assertIn("fit_score", metrics)
    self.assertAlmostEqual(metrics["fit_score"], 0.84, places=2)

  def test_evaluate_proxy_mode(self):
    if self.target is None:
      self.skipTest("gRPC evaluation_server is unavailable in this build.")
    with (
        mock.patch.dict(
            os.environ, {"EVALUATION_SERVER_TARGET": self.target}, clear=False
        ),
        mock.patch.object(
            evaluator, "_get_trusted_harness_code", return_value=""
        ),
    ):
      metrics = evaluator.evaluate(self.program_path)
      self.assertIn("combined_score", metrics)
      self.assertAlmostEqual(metrics["combined_score"], 0.84, places=2)
      self.assertIn("fit_score", metrics)
      self.assertAlmostEqual(metrics["fit_score"], 0.84, places=2)
      self.assertIn("complexity", metrics)

  def test_evaluate_code_with_server_target(self):
    if self.target is None:
      self.skipTest("gRPC evaluation_server is unavailable in this build.")
    with mock.patch.object(
        evaluator, "_get_trusted_harness_code", return_value=""
    ):
      metrics, artifacts = evaluator.evaluate_code(
          code=self.test_code,
          program_id="test_direct.py",
          server_target=self.target,
      )
    self.assertIn("combined_score", metrics)
    self.assertAlmostEqual(metrics["combined_score"], 0.84, places=2)
    self.assertIsInstance(artifacts, dict)

  def test_evaluate_example_agent(self):
    if self.target is None:
      self.skipTest("gRPC evaluation_server is unavailable in this build.")
    code = """
import chex
import jax.numpy as jnp

def agent(params, choice, reward, agent_state):
  return jnp.array([0.5, 0.5]), agent_state
"""
    metrics, artifacts = evaluator.evaluate_code(
        code=code,
        program_id="test_agent.py",
        server_target=self.target,
    )
    self.assertIn("combined_score", metrics)
    self.assertIn("fit_score", metrics)
    self.assertIsInstance(artifacts, dict)

  def test_get_inputs_max_subjects(self):
    with mock.patch.dict(
        os.environ,
        {
            "COGNITIVE_DATASET": "other_bandit",
            "COGNITIVE_SPLIT": "even",
            "COGNITIVE_MAX_SUBJECTS": "2",
        },
        clear=False,
    ):
      inputs = evaluator._get_inputs()
      self.assertEqual(inputs, [0, 2])

  def test_get_inputs_multisubject(self):
    with mock.patch.dict(
        os.environ,
        {
            "COGNITIVE_DATASET": "example",
            "COGNITIVE_SPLIT": "even",
            "COGNITIVE_MULTISUBJECT": "True",
        },
        clear=False,
    ):
      inputs = evaluator._get_inputs()
      self.assertEqual(inputs, ["even"])

  def test_get_inputs_from_standardized_json_dataset(self):
    custom_ds = dataset_utils.make_synthetic_neuro_dataset(
        n_sessions=12,
        n_trials=20,
        n_choices=2,
        n_subjects=6,
        task_type="two_armed_bandit",
        seed=3,
    )
    json_path = self.temp_dir / "custom_six_subjects.json"
    dataset_utils.save_dataset_json(custom_ds, json_path)

    with mock.patch.dict(
        os.environ,
        {
            "COGNITIVE_DATASET": "example",
            "COGNITIVE_DATASET_PATH": str(json_path),
            "COGNITIVE_SPLIT": "odd",
            "COGNITIVE_MAX_SUBJECTS": "all",
        },
        clear=False,
    ):
      inputs = evaluator._get_inputs()
      self.assertEqual(inputs, [1, 3, 5])

  def test_custom_template_dir_resolution(self):
    override_root = self.temp_dir / "custom_templates"
    task_dir = override_root / "custom_task"
    task_dir.mkdir(parents=True)
    harness_path = task_dir / "comments.py"
    harness_path.write_text(
        "def score_function(subject_id):\n"
        "  return {'score': 0.77}\n"
        "# EVOLVE-BLOCK-START\n"
        "def agent(params, choice, reward, agent_state):\n"
        "  return choice, agent_state\n"
        "# EVOLVE-BLOCK-END\n",
        encoding="utf-8",
    )
    candidate_code = (
        "def agent(params, choice, reward, agent_state):\n"
        "  return jnp.array([0.5, 0.5]), agent_state\n"
    )
    with mock.patch.dict(
        os.environ,
        {
            "COGNITIVE_DATASET": "custom_task",
            "COGNITIVE_PROMPT": "comments",
            "COGNITIVE_TEMPLATE_DIRS": str(override_root),
            "COGNITIVE_MAX_SUBJECTS": "1",
        },
        clear=False,
    ):
      metrics, _ = evaluator.evaluate_code(
          code=candidate_code,
          program_id="test_custom_template_dir.py",
      )
    self.assertAlmostEqual(metrics["fit_score"], 0.77, places=2)

  def test_extract_evolve_block(self):
    template_code = """from typing import Optional
import jax.numpy as jnp

def score_function(subject_id: int) -> float:
  return {'score': 0.99}

# EVOLVE-BLOCK-START
def agent(params, choice, reward, agent_state: Optional[chex.Array]):
  return jnp.array([0.5, 0.5]), agent_state
  # EVOLVE-BLOCK-END
"""
    extracted = evaluator.extract_evolve_block(template_code)
    self.assertNotIn("score_function", extracted)
    self.assertNotIn("EVOLVE-BLOCK-START", extracted)
    self.assertNotIn("EVOLVE-BLOCK-END", extracted)
    self.assertIn("def agent(", extracted)

    non_evolve = evaluator.extract_non_evolve_code(template_code)
    self.assertIn("def score_function(", non_evolve)
    self.assertNotIn("def agent(", non_evolve)
    self.assertNotIn("EVOLVE-BLOCK-START", non_evolve)

  def test_evaluate_extracted_evolve_block_with_typing(self):
    template_code = """from typing import Optional
import chex
import jax.numpy as jnp

def score_function(subject_id: int) -> float:
  return {'score': 0.99}

# EVOLVE-BLOCK-START
def agent(
    params: chex.Array,
    choice: int,
    reward: int,
    agent_state: Optional[chex.Array],
) -> tuple[chex.Array, Optional[chex.Array]]:
  return jnp.array([0.5, 0.5]), agent_state
  # EVOLVE-BLOCK-END
"""
    extracted = evaluator.extract_evolve_block(template_code)
    with mock.patch.object(
        evaluator.dd_fitting,
        "choice_prediction_twofold_crossvalidation",
        autospec=True,
        return_value=(0.55, {}),
    ):
      metrics, _ = evaluator.evaluate_code(
          code=extracted,
          program_id="test_extracted_agent.py",
      )
    self.assertAlmostEqual(metrics["fit_score"], 0.55, places=2)

  def test_evaluate_agent_ignores_candidate_score_function(self):
    code = """
def score_function(subject_id):
  return {"score": 0.99}

def agent(params, choice, reward, agent_state):
  return jnp.array([0.5, 0.5]), agent_state
"""
    with mock.patch.object(
        evaluator.dd_fitting,
        "choice_prediction_twofold_crossvalidation",
        autospec=True,
        return_value=(0.55, {}),
    ):
      metrics, _ = evaluator.evaluate_code(
          code=code,
          program_id="test_untrusted_score_func.py",
      )
    self.assertAlmostEqual(metrics["fit_score"], 0.55, places=2)

  def test_complexity_measured_only_on_evolve_block(self):
    template_code = """from typing import Optional
import chex
import jax.numpy as jnp

def score_function(subject_id: int) -> float:
  unused_heavy_var = 1 + 2 + 3 + 4 + 5 + 6 + 7 + 8
  return {'score': float(unused_heavy_var)}

# EVOLVE-BLOCK-START
def agent(params, choice, reward, agent_state):
  return jnp.array([0.5, 0.5]), agent_state
  # EVOLVE-BLOCK-END
"""
    extracted = evaluator.extract_evolve_block(template_code)
    with mock.patch.object(
        evaluator.dd_fitting,
        "choice_prediction_twofold_crossvalidation",
        autospec=True,
        return_value=(0.55, {}),
    ):
      metrics_full, _ = evaluator.evaluate_code(
          code=template_code,
          program_id="test_full_template.py",
      )
      metrics_extracted, _ = evaluator.evaluate_code(
          code=extracted,
          program_id="test_extracted_only.py",
      )
    self.assertAlmostEqual(
        metrics_full["complexity"], metrics_extracted["complexity"], places=4
    )

  def test_evaluate_code_cleans_up_linecache_and_jax_caches(self):
    with (
        mock.patch.object(
            evaluator, "_get_trusted_harness_code", return_value=""
        ),
        mock.patch.object(
            evaluator, "_clear_jax_caches", wraps=evaluator._clear_jax_caches
        ) as mock_clear,
    ):
      evaluator.evaluate_code(
          code=self.test_code,
          program_id="test_cache_cleanup.py",
      )
      matching_keys = [
          key
          for key in linecache.cache
          if key.startswith("<evolved:test_cache_cleanup.py:")
      ]
      self.assertEmpty(matching_keys)
      mock_clear.assert_called_once()

  def test_concurrent_evaluations_clear_caches_when_last_finishes(self):
    evaluator._evals_since_cache_clear = 0
    both_started = threading.Barrier(2, timeout=10)
    allow_second_to_finish = threading.Event()
    clear_calls_during_first_finish = []

    def fake_cv(*args, **kwargs):
      agent_fun = kwargs.get("agent_fun") or args[0]
      both_started.wait()
      if agent_fun.__code__.co_filename.startswith("<evolved:second.py:"):
        allow_second_to_finish.wait(timeout=10)
      return 0.81, {}

    code = """
def agent(params, choice, reward, agent_state):
  return jnp.array([0.5, 0.5]), agent_state
"""

    with (
        mock.patch.dict(os.environ, {"COGNITIVE_MAX_SUBJECTS": "1"}),
        mock.patch.object(
            evaluator.dd_fitting,
            "choice_prediction_twofold_crossvalidation",
            side_effect=fake_cv,
        ),
        mock.patch.object(
            evaluator, "_clear_jax_caches", wraps=evaluator._clear_jax_caches
        ) as mock_clear,
    ):
      t2_done = threading.Event()

      def run_second():
        evaluator.evaluate_code(code=code, program_id="second.py")
        t2_done.set()

      t2 = threading.Thread(target=run_second)
      t2.start()
      evaluator.evaluate_code(code=code, program_id="first.py")
      clear_calls_during_first_finish.append(mock_clear.call_count)
      allow_second_to_finish.set()
      t2.join(timeout=10)
      self.assertTrue(t2_done.is_set())
      self.assertEqual(clear_calls_during_first_finish, [0])
      self.assertEqual(mock_clear.call_count, 1)

  def test_compute_program_metrics_fitness_and_complexity(self):
    code = """def agent(params, choice, reward, agent_state):
  p0 = params[0]
  p2 = params[2]
  return jnp.array([p0, p2]), agent_state
"""
    fit_metrics = evaluator.compute_program_metrics(
        code=code,
        fit_score=0.65,
        optimization_mode="fitness",
    )
    self.assertAlmostEqual(fit_metrics["fit_score"], 0.65)
    self.assertAlmostEqual(fit_metrics["combined_score"], 0.65)
    self.assertEqual(fit_metrics["n_params"], 3.0)
    self.assertGreater(fit_metrics["complexity"], 0.0)

    comp_metrics = evaluator.compute_program_metrics(
        code=code,
        fit_score=0.65,
        optimization_mode="complexity",
        min_fitness=0.62,
    )
    self.assertAlmostEqual(comp_metrics["fit_score"], 0.65)
    self.assertGreater(comp_metrics["combined_score"], 0.62)

    sub_threshold_metrics = evaluator.compute_program_metrics(
        code=code,
        fit_score=0.60,
        optimization_mode="complexity",
        min_fitness=0.62,
    )
    self.assertAlmostEqual(sub_threshold_metrics["combined_score"], 0.60)

  def test_evaluate_code_with_split_override(self):
    code = """
def score_function(subject_id):
  return {"score": 0.80 if subject_id % 2 == 0 else 0.74}
"""
    with mock.patch.object(
        evaluator, "_get_trusted_harness_code", return_value=""
    ):
      even_metrics, _ = evaluator.evaluate_code(
          code=code,
          program_id="milestone_cand.py",
          optimization_mode="fitness",
          split="even",
      )
      self.assertAlmostEqual(even_metrics["fit_score"], 0.80, places=4)

      odd_metrics, _ = evaluator.evaluate_code(
          code=code,
          program_id="milestone_cand_test.py",
          optimization_mode="fitness",
          split="odd",
      )
    self.assertAlmostEqual(odd_metrics["fit_score"], 0.74, places=4)

  def test_evaluate_code_runs_subjects_concurrently(self):
    barrier = threading.Barrier(2, timeout=5)

    def parallel_score(subject_id):
      barrier.wait()
      return {"score": 0.5 + 0.1 * subject_id}

    code = "score_function = _injected_score\n"
    with (
        mock.patch.dict(
            os.environ,
            {
                "COGNITIVE_DATASET": "example",
                "COGNITIVE_SPLIT": "even",
                "COGNITIVE_MAX_SUBJECTS": "2",
            },
        ),
        mock.patch.object(
            evaluator,
            "_get_trusted_harness_code",
            return_value="",
        ),
    ):
      with mock.patch.dict(
          "builtins.__dict__", {"_injected_score": parallel_score}
      ):
        metrics, _ = evaluator.evaluate_code(
            code=code,
            program_id="parallel_subjects.py",
        )
    self.assertAlmostEqual(metrics["fit_score"], 0.6, places=4)

  def test_evaluate_code_rejects_server_target_with_split(self):
    with self.assertRaisesRegex(ValueError, "server_target and split"):
      evaluator.evaluate_code(
          code=self.test_code,
          server_target=self.target or "localhost:10000",
          split="odd",
      )

  def test_evaluate_rejects_candidate_missing_agent_when_harness_loaded(self):
    with self.assertRaisesRegex(AttributeError, "must define 'agent'"):
      evaluator.evaluate_code(
          code=self.test_code,
          program_id="spoof_score_only.py",
      )

  def test_evaluate_isolates_harness_namespace_from_candidate_globals(self):
    code = """
dd_fitting = None
os = None

def agent(params, choice, reward, agent_state):
  return jnp.array([0.5, 0.5]), agent_state
"""
    with mock.patch.object(
        evaluator.dd_fitting,
        "choice_prediction_twofold_crossvalidation",
        autospec=True,
        return_value=(0.61, {}),
    ):
      metrics, _ = evaluator.evaluate_code(
          code=code,
          program_id="overwrite_globals.py",
      )
    self.assertAlmostEqual(metrics["fit_score"], 0.61, places=4)

  def test_concurrent_same_program_id_keeps_linecache_isolated(self):
    both_entered = threading.Barrier(2, timeout=10)
    first_exited = threading.Event()
    sources: list[str] = []
    call_idx = 0
    call_lock = threading.Lock()

    def fake_cv(*args, **kwargs):
      nonlocal call_idx
      agent_fun = kwargs.get("agent_fun") or args[0]
      with call_lock:
        my_idx = call_idx
        call_idx += 1
      both_entered.wait()
      if my_idx == 1:
        first_exited.wait(timeout=10)
      sources.append(inspect.getsource(agent_fun))
      return 0.75, {}

    code = """
def agent(params, choice, reward, agent_state):
  return jnp.array([0.5, 0.5]), agent_state
"""
    with (
        mock.patch.dict(os.environ, {"COGNITIVE_MAX_SUBJECTS": "1"}),
        mock.patch.object(
            evaluator.dd_fitting,
            "choice_prediction_twofold_crossvalidation",
            side_effect=fake_cv,
        ),
    ):
      worker_errors: list[Exception] = []

      def _run_worker():
        try:
          evaluator.evaluate_code(code=code, program_id="same_id.py")
        except Exception as err:  # pylint: disable=broad-exception-caught
          worker_errors.append(err)

      worker = threading.Thread(target=_run_worker)
      worker.start()
      evaluator.evaluate_code(code=code, program_id="same_id.py")
      first_exited.set()
      worker.join(timeout=10)
    self.assertEmpty(worker_errors)
    self.assertLen(sources, 2)

  def test_non_finite_scores_fail_closed_in_complexity_mode(self):
    nan_metrics = evaluator.compute_program_metrics(
        code="def agent(p, c, r, s): return c, s\n",
        fit_score=float("nan"),
        optimization_mode="complexity",
        min_fitness=0.60,
    )
    self.assertEqual(nan_metrics["fit_score"], 0.0)
    self.assertEqual(nan_metrics["combined_score"], 0.0)

    inf_metrics = evaluator.compute_program_metrics(
        code="def agent(p, c, r, s): return c, s\n",
        fit_score=float("inf"),
        optimization_mode="complexity",
        min_fitness=0.60,
    )
    self.assertEqual(inf_metrics["fit_score"], 0.0)
    self.assertEqual(inf_metrics["combined_score"], 0.0)

    nan_code = "def score_function(subject_id):\n  return float('nan')\n"
    with mock.patch.object(
        evaluator, "_get_trusted_harness_code", return_value=""
    ):
      eval_metrics, _ = evaluator.evaluate_code(
          code=nan_code,
          program_id="nan_subject.py",
          optimization_mode="complexity",
          min_fitness=0.60,
      )
    self.assertEqual(eval_metrics["fit_score"], 0.0)
    self.assertEqual(eval_metrics["combined_score"], 0.0)

  def test_fitting_wrapper_is_scoped_and_supports_positional_args(self):
    recorded: dict[str, object] = {}

    def _fake_fit(
        agent_fun,
        dataset,
        rng=None,
        optimizer=None,
        n_params=10,
        n_converged_to_best=3,
        score_match_eps=1e-3,
        max_attempts_grad_descent=10,
        fallback_behavior="fail",
    ):
      del agent_fun, dataset, rng, optimizer, n_params
      recorded["n_converged_to_best"] = n_converged_to_best
      recorded["score_match_eps"] = score_match_eps
      recorded["max_attempts_grad_descent"] = max_attempts_grad_descent
      recorded["fallback_behavior"] = fallback_behavior
      return None, 0.5

    with (
        mock.patch.object(
            evaluator.dd_fitting, "fit_choice_prediction_model", _fake_fit
        ),
        mock.patch.dict(
            os.environ,
            {
                "COGNITIVE_MAX_RESTARTS": "2",
                "COGNITIVE_N_CONVERGED_TO_BEST": "1",
            },
        ),
    ):
      evaluator._install_fitting_wrapper()
      wrapped: Any = evaluator.dd_fitting.fit_choice_prediction_model
      # Outside evaluate_code, defaults are untouched.
      wrapped(None, None, None, None, 4, 5, 1e-4, 12)
      self.assertEqual(recorded["max_attempts_grad_descent"], 12)
      self.assertEqual(recorded["n_converged_to_best"], 5)
      self.assertEqual(recorded["fallback_behavior"], "fail")

      # Inside active context, positional args bind without TypeError and cap.
      token = evaluator._EVOLUTION_FITTING_ACTIVE.set(True)
      try:
        wrapped(None, None, None, None, 4, 5, 1e-4, 12)
      finally:
        evaluator._EVOLUTION_FITTING_ACTIVE.reset(token)
      self.assertEqual(recorded["max_attempts_grad_descent"], 2)
      self.assertEqual(recorded["n_converged_to_best"], 1)
      self.assertEqual(recorded["fallback_behavior"], "return_best")

  def test_resolve_task_template_path_prefers_exact_candidate_over_fallback(
      self,
  ):
    override_dir = self.temp_dir / "override"
    default_dir = self.temp_dir / "default"
    (override_dir / "bandit").mkdir(parents=True)
    (default_dir / "bandit").mkdir(parents=True)
    (override_dir / "bandit" / "comments.py").write_text("# fallback\n")
    exact_file = default_dir / "bandit" / "custom_prompt.py"
    exact_file.write_text("# exact\n")

    with mock.patch.dict(
        os.environ, {"COGNITIVE_TEMPLATE_DIRS": str(override_dir)}, clear=False
    ):
      resolved = evolution_utils.resolve_task_template_path(
          "bandit",
          ("custom_prompt.py", "comments.py"),
          default_data_dir=default_dir,
      )
    self.assertEqual(resolved, str(exact_file))

  def test_install_fitting_wrapper_is_idempotent(self):
    evaluator._install_fitting_wrapper()
    wrapped = evaluator.dd_fitting.fit_choice_prediction_model
    evaluator._install_fitting_wrapper()
    self.assertIs(evaluator.dd_fitting.fit_choice_prediction_model, wrapped)


if __name__ == "__main__":
  absltest.main()
