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

import json
import os
import types
from typing import Any
from unittest import mock

from absl.testing import absltest
from datadiver.evolution import evolution_utils
from datadiver.evolution.engines.openevolve import patch


class DummyProgram:

  def __init__(
      self,
      program_id: str,
      code: str = "",
      metrics: dict[str, Any] | None = None,
      iteration_found: int = 0,
      generation: int = 0,
      parent_id: str | None = None,
      metadata: dict[str, Any] | None = None,
  ):
    self.id = program_id
    self.code = code
    self.metrics = metrics or {}
    self.iteration_found = iteration_found
    self.generation = generation
    self.parent_id = parent_id
    self.metadata = metadata or {}


class DummyProgramDatabase:

  def __init__(self):
    self.programs: dict[str, DummyProgram] = {}
    self.last_iteration = 0

  def add(
      self,
      program: DummyProgram,
      iteration: int | None = None,
      target_island: int | None = None,
  ) -> str | None:
    def _orig_add(
        db: Any,
        prog: DummyProgram,
        iteration: int | None = None,
        target_island: int | None = None,
    ) -> str:
      del iteration, target_island
      db.programs[prog.id] = prog
      return prog.id

    return patch.patched_db_add(
        self,
        program,
        iteration=iteration,
        target_island=target_island,
        orig_fn=_orig_add,
    )


class PatchTest(absltest.TestCase):

  def test_heal_valid_code_unmodified(self):
    valid_code = "def foo(x):\n  return x + 1\n"
    self.assertEqual(patch.heal_truncated_python_code(valid_code), valid_code)

  def test_heal_unclosed_triple_quotes(self):
    truncated = '"""A module docstring\ndef foo():\n  return 42'
    healed = patch.heal_truncated_python_code(truncated)
    self.assertIn('"""', healed)
    self.assertTrue(healed.endswith('\n"""\n') or healed.endswith("\n"))

  def test_heal_trailing_broken_lines(self):
    broken = "def foo():\n  x = 10\n  y = x + \n"
    healed = patch.heal_truncated_python_code(broken)
    self.assertIn("x = 10", healed)
    self.assertNotIn("y = x +", healed)

  def test_robust_parse_full_rewrite_markdown(self):
    markdown = """Here is the updated model:
```python
def agent(params, choice, reward, state):
  return [0.5, 0.5], state
```
Hope this helps!"""
    extracted = patch.robust_parse_full_rewrite(markdown, language="python")
    self.assertIsNotNone(extracted)
    self.assertIn("def agent(", extracted)
    self.assertNotIn("```", extracted)

  def test_robust_parse_full_rewrite_unclosed_block(self):
    truncated_response = """```python
def agent(params, choice, reward, state):
  return [0.5, 0.5], state"""
    extracted = patch.robust_parse_full_rewrite(
        truncated_response, language="python"
    )
    self.assertIsNotNone(extracted)
    self.assertIn("def agent(", extracted)

  def test_robust_extract_diffs_crlf_multiline_and_mixed(self):
    diff_text = (
        "<<<<<<< SEARCH\n"
        "first_old = 1\n"
        "=======\n"
        "first_new = 2\n"
        ">>>>>>> REPLACE\n"
        "<<<<<<< SEARCH\r\n"
        "old_line_1 = 1\r\n"
        "old_line_2 = 2\r\n"
        "=======\r\n"
        "new_line_1 = 3\r\n"
        "new_line_2 = 4\r\n"
        ">>>>>>> REPLACE"
    )
    lf_only_pattern = r"<<<<<<< SEARCH\n(.*?)=======\n(.*?)>>>>>>> REPLACE"
    diffs = patch.robust_extract_diffs(diff_text, diff_pattern=lf_only_pattern)
    self.assertLen(diffs, 2)
    self.assertEqual(diffs[0], ("first_old = 1", "first_new = 2"))
    self.assertEqual(
        diffs[1],
        ("old_line_1 = 1\nold_line_2 = 2", "new_line_1 = 3\nnew_line_2 = 4"),
    )
    self.assertNotIn("\r", diffs[1][0])
    self.assertNotIn("\r", diffs[1][1])

  def test_robust_parse_full_rewrite_skips_python_healing_for_other_languages(
      self,
  ):
    cpp_response = (
        "```cpp\n"
        "#include <iostream>\n"
        "int main() {\n"
        "  std::cout << 42;\n"
        "  return 0;\n"
        "}\n"
        "```"
    )
    extracted = patch.robust_parse_full_rewrite(cpp_response, language="cpp")
    self.assertIsNotNone(extracted)
    self.assertIn("std::cout << 42;", extracted)
    self.assertIn("return 0;", extracted)

  def test_db_add_discards_zero_and_error_candidates(self):
    db = DummyProgramDatabase()
    seed = DummyProgram(
        program_id="seed_0",
        code="def f(): return 1",
        metrics={"fit_score": 0.61, "combined_score": 0.61},
        iteration_found=0,
    )
    db.add(seed, iteration=0, target_island=0)
    self.assertIn("seed_0", db.programs)

    bad_child = DummyProgram(
        program_id="bad_1",
        code="def f(): raise RuntimeError()",
        metrics={"fit_score": 0.0, "combined_score": 0.0, "error": 1.0},
        iteration_found=1,
    )
    admitted = db.add(bad_child, iteration=1, target_island=0)
    self.assertIsNone(admitted)
    self.assertNotIn("bad_1", db.programs)
    self.assertEqual(db.last_iteration, 1)

  def test_db_add_discards_sub_threshold_in_complexity_mode(self):
    db = DummyProgramDatabase()
    seed = DummyProgram(
        program_id="seed_valid",
        code="def f(): return 1",
        metrics={"fit_score": 0.64, "combined_score": 0.94},
        iteration_found=0,
    )
    with mock.patch.dict(
        os.environ, {"OPTIMIZATION_MODE": "complexity", "MIN_FITNESS": "0.635"}
    ):
      db.add(seed, iteration=0, target_island=0)
      self.assertIn("seed_valid", db.programs)

      sub_child = DummyProgram(
          program_id="sub_1",
          code="def f(): return 0",
          metrics={"fit_score": 0.62, "combined_score": 0.62},
          iteration_found=2,
      )
      admitted = db.add(sub_child, iteration=2, target_island=0)
      self.assertIsNone(admitted)
      self.assertNotIn("sub_1", db.programs)

      good_child = DummyProgram(
          program_id="good_2",
          code="def f(): return 2",
          metrics={"fit_score": 0.638, "combined_score": 0.95},
          iteration_found=3,
      )
      db.add(good_child, iteration=3, target_island=0)
      self.assertIn("good_2", db.programs)

  def test_program_fit_score_falls_back_when_fit_score_is_none(self):
    prog = DummyProgram(
        program_id="p_none",
        metrics={"fit_score": None, "combined_score": 0.72},
    )
    self.assertAlmostEqual(patch._program_fit_score(prog), 0.72)

  def test_db_add_skips_trajectory_when_orig_returns_none(self):
    traj_dir = self.create_tempdir().full_path
    db = DummyProgramDatabase()
    prog = DummyProgram(
        program_id="rejected",
        code="def agent(): return 1\n",
        metrics={"fit_score": 0.7, "combined_score": 0.7},
    )
    fake_artifacts = mock.MagicMock()
    with (
        mock.patch.dict(os.environ, {"EVOLUTION_TRAJECTORY_DIR": traj_dir}),
        mock.patch.object(
            patch, "_get_artifacts_module", return_value=fake_artifacts
        ),
    ):
      added = patch.patched_db_add(
          db, prog, iteration=0, target_island=0, orig_fn=lambda *a, **k: None
      )
    self.assertIsNone(added)
    fake_artifacts.append_trajectory_record.assert_not_called()

  def test_apply_patches_is_idempotent(self):
    fake_db_mod = types.ModuleType("openevolve.database")

    class FakeDB:

      def add(self, program, iteration=None, target_island=None):
        del iteration, target_island
        return program.id

    setattr(fake_db_mod, "ProgramDatabase", FakeDB)

    def _fake_import(name: str):
      if name == "openevolve.database":
        return fake_db_mod
      raise ModuleNotFoundError(name)

    with mock.patch.object(
        patch.importlib, "import_module", side_effect=_fake_import
    ):
      self.assertTrue(patch.apply_patches())
      first_wrapped = FakeDB.add
      self.assertTrue(patch.apply_patches())
      self.assertIs(FakeDB.add, first_wrapped)

  def test_db_add_persists_initial_program_and_skips_migrants(self):
    traj_dir = self.create_tempdir().full_path
    db = DummyProgramDatabase()
    migrant = DummyProgram(
        program_id="migrant_copy",
        code="def agent(): return 2\n",
        metrics={"fit_score": 0.90, "combined_score": 0.90},
        iteration_found=0,
        generation=4,
        parent_id=None,
        metadata={"migrant": True},
    )
    seed = DummyProgram(
        program_id="seed_root",
        code="def agent(): return 1\n",
        metrics={"fit_score": 0.62, "combined_score": 0.62},
        iteration_found=0,
        generation=0,
        parent_id=None,
    )
    later_migrant = DummyProgram(
        program_id="migrant_after",
        code="def agent(): return 3\n",
        metrics={"fit_score": 0.95, "combined_score": 0.95},
        iteration_found=0,
        generation=0,
        parent_id=None,
        metadata={"migrant": True},
    )
    with mock.patch.dict(os.environ, {"EVOLUTION_TRAJECTORY_DIR": traj_dir}):
      db.add(migrant, iteration=None, target_island=1)
      initial_info_path = os.path.join(
          traj_dir, "initial", "initial_program_info.json"
      )
      self.assertFalse(os.path.exists(initial_info_path))

      db.add(seed, iteration=0, target_island=0)
      self.assertTrue(os.path.exists(initial_info_path))

      db.add(later_migrant, iteration=0, target_island=2)

    with open(initial_info_path, "r", encoding="utf-8") as info_file:
      saved_info = json.load(info_file)
    self.assertEqual(saved_info["id"], "seed_root")
    self.assertAlmostEqual(saved_info["metrics"]["fit_score"], 0.62)
    with open(
        os.path.join(traj_dir, "initial", "initial_program.py"),
        "r",
        encoding="utf-8",
    ) as code_file:
      self.assertEqual(code_file.read(), "def agent(): return 1\n")

  def test_write_initial_program_info_does_not_truncate_on_bad_metrics(self):
    traj_dir = self.create_tempdir().full_path
    with self.assertRaises(TypeError):
      evolution_utils.write_initial_program_info(
          traj_dir,
          program_id="bad_seed",
          metrics={"unserializable": object()},
      )
    initial_info_path = os.path.join(
        traj_dir, "initial", "initial_program_info.json"
    )
    self.assertFalse(os.path.exists(initial_info_path))

  def test_db_add_survives_non_serializable_initial_metrics(self):
    traj_dir = self.create_tempdir().full_path
    db = DummyProgramDatabase()
    seed = DummyProgram(
        program_id="seed_non_json",
        code="def agent(): return 1\n",
        metrics={"fit_score": 0.62, "bad_obj": object()},
        iteration_found=0,
        generation=0,
        parent_id=None,
    )
    with mock.patch.dict(os.environ, {"EVOLUTION_TRAJECTORY_DIR": traj_dir}):
      admitted = db.add(seed, iteration=0, target_island=0)
    self.assertEqual(admitted, "seed_non_json")
    self.assertIn("seed_non_json", db.programs)
    self.assertFalse(
        os.path.exists(
            os.path.join(traj_dir, "initial", "initial_program_info.json")
        )
    )


if __name__ == "__main__":
  absltest.main()
