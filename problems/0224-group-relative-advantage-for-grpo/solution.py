import torch

def compute_group_relative_advantage(rewards: torch.Tensor) -> torch.Tensor:
    """
    Compute the Group Relative Advantage for GRPO using PyTorch.
    
    Args:
        rewards: 1D tensor of rewards for a group of outputs
        
    Returns:
        1D tensor of normalized advantages
    """
    # Your code here
    if rewards.numel() > 0 and torch.all(rewards == rewards[0]):
        return torch.zeros_like(rewards)

    rewards = rewards.detach()
    mean = rewards.mean(dim=-1, keepdim=True)
    std = rewards.std(dim=-1, keepdim=True, unbiased=False)
    adv = (rewards - mean) / std.clamp_min(1e-6)
    return adv