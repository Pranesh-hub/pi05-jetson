"""Random weights in the sizes of pi0.5, instead of the 7.5 GB file: for measuring the speed only, the answers mean nothing."""
import re

import numpy as np
import torch

SIZES = (
    (r"patch_embedding\.weight", (1152, 3, 14, 14)), (r"position_embedding\.weight", (256, 1152)), (r"multi_modal_projector.*weight", (2048, 1152)), (r"multi_modal_projector.*bias", (2048,)),
    (r"vision_tower.*(self_attn\.\w+)\.weight", (1152, 1152)), (r"vision_tower.*fc1\.weight", (4304, 1152)), (r"vision_tower.*fc1\.bias", (4304,)), (r"vision_tower.*fc2\.weight", (1152, 4304)), (r"vision_tower", (1152,)),
    (r"language_model.*[qo]_proj", (2048, 2048)), (r"language_model.*[kv]_proj", (256, 2048)), (r"language_model.*(gate|up)_proj", (16384, 2048)), (r"language_model.*down_proj", (2048, 16384)), (r"language_model.*norm", (2048,)),
    (r"gemma_expert.*q_proj", (2048, 1024)), (r"gemma_expert.*[kv]_proj", (256, 1024)), (r"gemma_expert.*o_proj", (1024, 2048)), (r"gemma_expert.*(gate|up)_proj", (4096, 1024)), (r"gemma_expert.*down_proj", (1024, 4096)),
    (r"dense\.weight", (3072, 1024)), (r"dense\.bias", (3072,)), (r"action_in_proj\.weight", (1024, 32)), (r"action_in_proj\.bias", (1024,)), (r"action_out_proj\.weight", (32, 1024)), (r"action_out_proj\.bias", (32,)),
    (r"time_mlp.*weight", (1024, 1024)), (r"time_mlp.*bias", (1024,)))


class Weights:
    """In place of weights.SafeTensors"""

    def tensor(self, name, dtype=None, device="cpu"):
        shape = next(s for p, s in SIZES if re.search(p, name))
        return (torch.randn(shape, device=device) * (0.5 / shape[-1] ** 0.5 if len(shape) > 1 else 0.02)).to(dtype or torch.float32)

    def __contains__(self, name):
        return False

    def eight(self, name, make):
        return make()

    def rows(self, name, ids, dtype=None):
        return (torch.randn(len(ids), 2048) * 0.02).to(dtype or torch.float32)


class Prompt:
    """In place of prompt.Prompt: 100 tokens, as with a usual instruction"""

    def ids(self, task, state):
        return list(range(2, 102))

    def words(self, task):
        return 12


NORMAL = {"observation.state.mean": np.zeros(8, np.float32), "observation.state.std": np.ones(8, np.float32), "action.mean": np.zeros(7, np.float32), "action.std": np.ones(7, np.float32)}
