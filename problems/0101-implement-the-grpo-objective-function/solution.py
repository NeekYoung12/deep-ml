import torch

def grpo_objective(rhos, A, pi_theta_old, pi_theta_ref, epsilon=0.2, beta=0.01) -> torch.Tensor:
    """
    Compute the GRPO objective function.

    Args:
        rhos: List of likelihood ratios (pi_theta / pi_theta_old).
        A: List of advantage estimates.
        pi_theta_old: List of old policy probabilities.
        pi_theta_ref: List of reference policy probabilities.
        epsilon: Clipping parameter for the surrogate objective.
        beta: KL divergence penalty coefficient.

    Returns:
        The computed GRPO objective value as a torch.Tensor.
    """
    # convert to tensor
    rhos = torch.as_tensor(rhos, dtype=torch.float32)
    A = torch.as_tensor(A, dtype=torch.float32)
    pi_theta_old = torch.as_tensor(pi_theta_old, dtype=torch.float32)
    pi_theta_ref = torch.as_tensor(pi_theta_ref, dtype=torch.float32)
    pi_theta = rhos * pi_theta_old 

    surrogate_1 = rhos * A 
    surrogate_2 = torch.clamp(rhos, 1 - epsilon, 1 + epsilon) * A 
    surrogate = torch.minimum(surrogate_1, surrogate_2) 

    ref_ratio = pi_theta_ref / pi_theta 
    kl = rhos * (ref_ratio - torch.log(ref_ratio) - 1)

    sample_objective = surrogate - beta * kl 

    return sample_objective.mean()
