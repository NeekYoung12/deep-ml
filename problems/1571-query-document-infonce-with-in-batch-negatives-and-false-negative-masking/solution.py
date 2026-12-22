import numpy as np


def _raw_logits(Q, P, N=None, tau=0.05):
    Q = np.asarray(Q, dtype=float)
    P = np.asarray(P, dtype=float)

    if N is None:
        candidates = P 
    else:
        N = np.asarray(N, dtype=float)
        candidates = np.concatenate([P, N], axis=0)

    q_norm = np.linalg.norm(Q, axis=1, keepdims=True)
    c_norm = np.linalg.norm(candidates, axis=1, keepdims=True)

    Q_normalized = Q / np.maximum(q_norm, 1e-12)
    C_normalized = candidates / np.maximum(c_norm, 1e-12)

    cosine_similarity = Q_normalized @ C_normalized.T 
    return cosine_similarity / tau


def _positive_log_probabilities(Q, P, N=None, tau=0.05, mask=None):
    logits = _raw_logits(Q, P, N, tau)
    B = Q.shape[0]

    if mask is not None: 
        mask = np.asarray(mask, dtype=bool)

        logits[:, :B] = np.where(
            mask,
            -np.inf,
            logits[:, :B]
        )

    row_max = np.max(logits, axis=1, keepdims=True)
    log_denominator = (
        row_max[:, 0]
        + np.log(
            np.exp(logits - row_max).sum(axis=1)
        )
    )

    row_indices = np.arange(B)
    positive_logits = logits[row_indices, row_indices]
    return positive_logits - log_denominator 


def similarity_logits(Q, P, N=None, tau=0.05):
    # TODO: cosine(Q, [P; N]) / tau, rounded to 4 decimals
    logits = _raw_logits(Q, P, N, tau)
    return np.round(logits, 4)


def duplicate_mask(query_ids, positive_ids):
    # TODO: True at [i, j] when i != j and a query id or positive id is shared
    query_ids = np.asarray(query_ids)
    positive_ids = np.asarray(positive_ids)
    B = len(query_ids)

    same_query = query_ids[:, None] == query_ids[None, :]
    same_positive = (
        positive_ids[:, None] == positive_ids[None, :]
    )

    off_diagonal = ~np.eye(B, dtype=bool)

    return off_diagonal & (same_query | same_positive)


def infonce(Q, P, N=None, tau=0.05, mask=None):
    # TODO: mean of -log softmax probability of the positive, masked entries at -inf, rounded to 4 decimals
    log_positive_probs = _positive_log_probabilities(
        Q, P, N, tau, mask
    )

    loss = float(np.mean(-log_positive_probs))
    return round(loss, 4) + 0.0


def positive_probabilities(Q, P, N=None, tau=0.05, mask=None):
    # TODO: softmax probability of the positive per query, rounded to 4 decimals
    log_positive_probs = _positive_log_probabilities(
        Q, P, N, tau, mask
    )

    return np.round(np.exp(log_positive_probs), 4)
