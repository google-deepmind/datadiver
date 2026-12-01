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

"""Centralized defaults and constants for cognitive evolution tasks."""

import enum
from typing import Final


class OptimizationMode(enum.StrEnum):
  """Optimization objective modes for evolutionary search."""

  FITNESS = "fitness"
  COMPLEXITY = "complexity"


# Optimization and evaluation defaults
DEFAULT_TASK: Final[str] = "rat_bandit/comments"
DEFAULT_MAX_RESTARTS: Final[int] = 10
DEFAULT_MAX_SUBJECTS: Final[str] = "all"
DEFAULT_N_CONVERGED_TO_BEST: Final[int] = 3
DEFAULT_MIN_FITNESS: Final[float] = 0.65
DEFAULT_SCORE_MATCH_EPS: Final[float] = 1e-2
DEFAULT_CONVERGENCE_THRESH: Final[float] = 1e-6
DEFAULT_OPTIMIZATION_MODE: Final[OptimizationMode] = OptimizationMode.FITNESS
DEFAULT_COMPLEXITY_METRIC: Final[str] = "normalized_negative_halstead_effort"
DEFAULT_CHECKPOINT_INTERVAL: Final[int] = 25

# Evaluation server RPC defaults
DEFAULT_EVALUATION_TIMEOUT: Final[int] = 1860
