from math import ceil


def negative_text_rank_score(margins, method):
    """Reduce each candidate's margins across ID classes to one ranking score."""
    if method == 'mean':
        return margins.mean(dim=1)
    if method == 'p05':
        rank = ceil(0.05 * margins.size(1))
        return margins.kthvalue(rank, dim=1).values
    raise ValueError(f'Unknown negative text ranking: {method!r}')
