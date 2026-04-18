import torch
import math


def uniform(tensor, scale=0.05):
    """Uniform initialization.
    
    Args:
        tensor: Tensor to initialize
        scale: Range of uniform distribution (-scale, scale)
    """
    if tensor is not None:
        tensor.data.uniform_(-scale, scale)


def glorot(tensor):
    """Glorot & Bengio (AISTATS 2010) initialization.
    
    Args:
        tensor: Tensor to initialize
    """
    if tensor is not None:
        stdv = math.sqrt(6.0 / (tensor.size(-2) + tensor.size(-1)))
        tensor.data.uniform_(-stdv, stdv)


def zeros(tensor):
    """All zeros initialization.
    
    Args:
        tensor: Tensor to initialize
    """
    if tensor is not None:
        tensor.data.fill_(0)


def ones(tensor):
    """All ones initialization.
    
    Args:
        tensor: Tensor to initialize
    """
    if tensor is not None:
        tensor.data.fill_(1)
