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

"""Core dataset containers and argument specifications for datadiver."""

from datadiver.library import neuro_dataset

TaskType = neuro_dataset.TaskType
to_task_type = neuro_dataset.to_task_type
PADDING_VALUES = neuro_dataset.PADDING_VALUES
ArgSpec = neuro_dataset.ArgSpec
DEFAULT_AGENT_SIGNATURE = neuro_dataset.DEFAULT_AGENT_SIGNATURE
BehavioralChoiceDataset = neuro_dataset.BehavioralChoiceDataset
NeuroDataset = neuro_dataset.NeuroDataset

__all__ = [
    "TaskType",
    "to_task_type",
    "PADDING_VALUES",
    "ArgSpec",
    "DEFAULT_AGENT_SIGNATURE",
    "BehavioralChoiceDataset",
    "NeuroDataset",
]
