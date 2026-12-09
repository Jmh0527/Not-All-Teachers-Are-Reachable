"""Capped SoftOverlong reward plugin for MS-Swift.
"""
from typing import List, Optional, TYPE_CHECKING, Union

from swift.rewards.orm import ORM, orms

if TYPE_CHECKING:
    from swift.megatron.arguments import MegatronArguments
    from swift.rlhf_trainers import GRPOConfig


class CappedSoftOverlong(ORM):
    """SoftOverlong with penalty capped at -1.0 after soft_max_length."""

    def __init__(self, args: Optional[Union['GRPOConfig', 'MegatronArguments']] = None, **kwargs):
        super().__init__(args)
        assert args.soft_cache_length < args.soft_max_length
        self.soft_max_length = args.soft_max_length
        self.soft_cache_length = args.soft_cache_length

    def __call__(self, completions, **kwargs) -> List[float]:
        rewards = []
        response_token_ids = kwargs.get('response_token_ids')
        for ids in response_token_ids:
            completion_length = len(ids)
            expected_len = self.soft_max_length - self.soft_cache_length
            exceed_len = completion_length - expected_len
            # max(..., -1.0): 超过 soft_max_length 后惩罚封顶在 -1.0, 不继续加深
            rewards.append(max(min(-exceed_len / self.soft_cache_length, 0), -1.0))
        return rewards


orms['capped_soft_overlong'] = CappedSoftOverlong
