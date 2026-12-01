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

"""Unit tests verifying markdown section extraction and config parsing."""

import json
import os

from absl.testing import absltest
from datadiver.evolution import prompt_parser

_SAMPLE_PROMPT_MD = """\
You are a renowned computational cognitive neuroscientist.
{stage_objective}

# Context

## Program structure
The program you are writing will have the name `agent`, and will implement an agent.

## *SEARCH/REPLACE block* Rules:
1. Opening fence
2. {replace}

## Task
{task_instruction} {focus_sentence}
"""

_SAMPLE_CONFIG_JSON = {
    "template": {
        "format_args": {
            "stage_objective": [
                ["These programs will be scored based on behavior.", 1.0]
            ],
            "stage_examples": [["Example substitution", 1.0]],
            "task_instruction": [["Simplify the code.", 0.5]],
            "focus_sentence": [["Keep it clean.", 1.0]],
        }
    }
}


class PromptParserTest(absltest.TestCase):

  def setUp(self):
    super().setUp()
    self.temp_dir = self.create_tempdir().full_path
    self.prompt_path = os.path.join(self.temp_dir, "base_prompt.md")
    with open(self.prompt_path, "w", encoding="utf-8") as f:
      f.write(_SAMPLE_PROMPT_MD)

    self.config_path = os.path.join(self.temp_dir, "prompt_config.json")
    with open(self.config_path, "w", encoding="utf-8") as f:
      json.dump(_SAMPLE_CONFIG_JSON, f)

  def test_parse_prompt_md(self):
    sections = prompt_parser.parse_prompt_md(
        self.prompt_path,
        substitutions={"stage_objective": "Test objective"},
    )

    self.assertIn("persona", sections)
    self.assertIn("computational cognitive neuroscientist", sections["persona"])
    self.assertIn("Test objective", sections["persona"])

    self.assertIn("program_structure", sections)
    self.assertIn("agent", sections["program_structure"])

    self.assertIn("search_replace_rules", sections)
    self.assertIn(">>>>>>> REPLACE", sections["search_replace_rules"])

    self.assertIn("task", sections)
    self.assertIn("task_instruction", sections["task"])

  def test_load_prompt(self):
    sections, variations = prompt_parser.load_prompt(
        self.config_path,
        prompt_md_path=self.prompt_path,
    )

    self.assertIn("persona", sections)
    self.assertIn("These programs will be scored", sections["persona"])
    self.assertIn("search_replace_rules", sections)
    self.assertIn("task_instruction", variations)
    self.assertEqual(variations["task_instruction"][0], "Simplify the code.")
    self.assertIn("focus_sentence", variations)

  def test_parse_prompt_config_json(self):
    variations = prompt_parser.parse_prompt_config_json(self.config_path)
    self.assertIn("task_instruction", variations)
    self.assertIn("focus_sentence", variations)
    self.assertIn("stage_objective", variations)

  def test_parse_prompt_config_json_mapping(self):
    variations = prompt_parser.parse_prompt_config_json(_SAMPLE_CONFIG_JSON)
    self.assertIn("task_instruction", variations)
    self.assertIn("focus_sentence", variations)
    self.assertIn("stage_objective", variations)

  def test_parse_prompt_md_missing_program_structure_raises(self):
    invalid_path = os.path.join(self.temp_dir, "missing_program_structure.md")
    with open(invalid_path, "w", encoding="utf-8") as f:
      f.write("# Header\n## SEARCH/REPLACE block Rules:\nRules content\n")
    with self.assertRaisesRegex(
        ValueError, r"Could not find 'Program structure' section"
    ):
      prompt_parser.parse_prompt_md(invalid_path)

  def test_parse_prompt_md_missing_search_replace_rules_raises(self):
    invalid_path = os.path.join(self.temp_dir, "missing_search_replace.md")
    with open(invalid_path, "w", encoding="utf-8") as f:
      f.write("# Header\n## Program structure\nProgram content\n")
    with self.assertRaisesRegex(
        ValueError, r"Could not find 'SEARCH/REPLACE rules' section"
    ):
      prompt_parser.parse_prompt_md(invalid_path)


if __name__ == "__main__":
  absltest.main()
