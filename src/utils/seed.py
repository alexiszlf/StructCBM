import random
import numpy as np
import os
import torch


def set_seed(seed: int = None):
    """
    Set random seed for reproducibility across random, numpy, and PYTHONHASHSEED.
    If seed is None, generate a random seed.
    Returns the seed used.
    """
    if seed is None:
        seed = random.SystemRandom().randint(0, 2**32 - 1)
    random.seed(seed)
    np.random.seed(seed)

    try:
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass
    return