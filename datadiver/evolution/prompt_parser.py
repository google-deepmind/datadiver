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

"""Utility for parsing unified prompt.md files for different engines.

Expectations for prompt.md structure:
1. Persona/Role is at the very beginning of the file, before the first
   markdown header (e.g. "# Context").
2. Sections are defined by markdown headers (starting with # or ##).
3. Section "Program structure" contains instructions about the JAX agent format.
4. Section "Rules" or "Guidelines" (specifically matching "SEARCH/REPLACE")
   contains the instructions and examples for the search/replace block format.
   Note: Examples in prompt.md use a {replace} placeholder which needs to be
   resolved to ">>>>>>> REPLACE" for OpenEvolve compatibility.
"""

from collections.abc import Mapping
import json
import os
import re
from typing import Any, Final

_HEADER_PATTERN: Final[re.Pattern[str]] = re.compile(
    r"^#+ (.*)$", re.MULTILINE
)
_REPLACE_PLACEHOLDER: Final[str] = "{replace}"
_OPENEVOLVE_REPLACE_DELIMITER: Final[str] = ">>>>>>> REPLACE"
_DEFAULT_PROMPT_MD_FILENAME: Final[str] = "base_prompt.md"
_DEFAULT_SUBSTITUTION_KEYS: Final[tuple[str, ...]] = (
    "stage_objective",
    "stage_examples",
)


def parse_prompt_md(
    path: str,
    substitutions: Mapping[str, str] | None = None,
) -> dict[str, str]:
  """Parses prompt markdown template into sections.

  Args:
    path: Path to the prompt markdown file.
    substitutions: Optional dictionary of placeholder strings (e.g.
      'stage_objective') to replace before parsing.

  Returns:
    Dict containing:
      - 'persona': The intro text (role).
      - 'program_structure': Content under '## Program structure'.
      - 'search_replace_rules': Content under '## *SEARCH/REPLACE block* Rules:'
        (with {replace} resolved to >>>>>>> REPLACE).
      - 'task': Content under '## Task' (if present).

  Raises:
    ValueError: If required sections ('Program structure' or
      'SEARCH/REPLACE rules') are missing from the prompt markdown.
  """
  with open(path, "r", encoding="utf-8") as f:
    content = f.read()

  if substitutions:
    for placeholder, val in substitutions.items():
      content = content.replace(f"{{{placeholder}}}", val)

  sections = {}

  # 1. Extract Persona (everything before the first header)
  first_header_match = _HEADER_PATTERN.search(content)
  if first_header_match:
    sections["persona"] = content[: first_header_match.start()].strip()
  else:
    sections["persona"] = content.strip()
    return sections

  # 2. Extract sections by headers
  headers = list(_HEADER_PATTERN.finditer(content))

  for i, header_match in enumerate(headers):
    header_title = header_match.group(1).strip()
    start_pos = header_match.end()
    end_pos = headers[i + 1].start() if i + 1 < len(headers) else len(content)
    section_content = content[start_pos:end_pos].strip()

    header_title_lower = header_title.lower()
    if "program structure" in header_title_lower:
      sections["program_structure"] = section_content
    elif (
        "search/replace" in header_title_lower and "rules" in header_title_lower
    ):
      resolved_content = section_content.replace(
          _REPLACE_PLACEHOLDER, _OPENEVOLVE_REPLACE_DELIMITER
      )
      sections["search_replace_rules"] = resolved_content
    elif header_title_lower.startswith("task"):
      sections["task"] = section_content

  # Validate required sections
  if "program_structure" not in sections:
    raise ValueError(
        "Could not find 'Program structure' section in prompt file"
    )
  if "search_replace_rules" not in sections:
    raise ValueError(
        "Could not find 'SEARCH/REPLACE rules' section in prompt file"
    )

  return sections


def parse_prompt_config_json(
    config: str | Mapping[str, Any],
) -> dict[str, list[str]]:
  """Parses prompt config JSON and flattens weighted variations.

  Args:
    config: Path to the prompt_config.json file, or an already-loaded mapping.

  Returns:
    Dict mapping placeholder keys to flat lists of strings, where items
    are replicated proportional to their weights to simulate weighted sampling.
  """
  if isinstance(config, Mapping):
    data = config
  else:
    with open(config, "r", encoding="utf-8") as f:
      data = json.load(f)

  template = data.get("template") or {}
  format_args = template.get("format_args") or {}
  variations = {}

  for key, options in format_args.items():
    flat_options = []
    for option_data in options:
      if isinstance(option_data, (list, tuple)) and len(option_data) == 2:
        val, weight = option_data
        count = int(round(float(weight) * 100))
        flat_options.extend([val] * count)
      else:
        flat_options.append(str(option_data))
    variations[key] = flat_options

  return variations


def load_prompt(
    prompt_config_path: str,
    prompt_md_path: str | None = None,
) -> tuple[dict[str, str], dict[str, list[str]]]:
  """Loads prompt sections and variations from config and markdown template.

  Args:
    prompt_config_path: Path to the prompt configuration JSON.
    prompt_md_path: Optional explicit path to prompt template markdown. If not
      provided, extracts 'template_path' from the config file, or defaults to
      base_prompt.md in the same directory.

  Returns:
    A tuple of (prompt_sections, variations).
  """
  with open(prompt_config_path, "r", encoding="utf-8") as f:
    config_data = json.load(f)

  variations = parse_prompt_config_json(config_data)

  if not prompt_md_path:
    template = config_data.get("template") or {}
    template_path = template.get("template_path")
    if template_path:
      if os.path.exists(template_path):
        prompt_md_path = template_path
      else:
        config_dir = os.path.dirname(os.path.abspath(prompt_config_path))
        basename = os.path.basename(template_path)
        candidate = os.path.join(config_dir, basename)
        if os.path.exists(candidate):
          prompt_md_path = candidate

  if not prompt_md_path or not os.path.exists(prompt_md_path):
    config_dir = os.path.dirname(os.path.abspath(prompt_config_path))
    prompt_md_path = os.path.join(config_dir, _DEFAULT_PROMPT_MD_FILENAME)

  substitutions = {}
  for key in _DEFAULT_SUBSTITUTION_KEYS:
    if key in variations and variations[key]:
      substitutions[key] = variations[key][0]

  sections = parse_prompt_md(prompt_md_path, substitutions=substitutions)
  return sections, variations
