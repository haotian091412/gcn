import torch
import torch.nn as nn
import torch.nn.functional as F
import math


def glorot_init(tensor):
    """Glorot & Bengio (AISTATS 2010) initialization."""
    if tensor is not None:
        stdv = math.sqrt(6.0 / (tensor.size(-2) + tensor.size(-1)))
        tensor.data.uniform_(-stdv, stdv)


def zeros_init(tensor):
    """All zeros initialization."""
    if tensor is not None:
        tensor.data.fill_(0)


class Dense(nn.Module):
    """Dense layer.
    
    Args:
        input_dim: Input feature dimension
        output_dim: Output feature dimension
        dropout: Dropout rate (default: 0.)
        act: Activation function (default: F.relu)
        bias: Whether to use bias (default: False)
        sparse_inputs: Whether inputs are sparse tensors (default: False)
    """
    def __init__(self, input_dim, output_dim, dropout=0., act=F.relu, bias=False, 
                 sparse_inputs=False, **kwargs):
        super(Dense, self).__init__(**kwargs)
        
        self.input_dim = input_dim
        self.output_dim = output_dim
        self.dropout = dropout
        self.act = act
        self.sparse_inputs = sparse_inputs
        
        self.weight = nn.Parameter(torch.FloatTensor(input_dim, output_dim))
        if bias:
            self.bias = nn.Parameter(torch.FloatTensor(output_dim))
        else:
            self.register_parameter('bias', None)
        
        self.reset_parameters()
    
    def reset_parameters(self):
        glorot_init(self.weight)
        zeros_init(self.bias)
    
    def forward(self, x, training=True):
        """Forward pass.
        
        Args:
            x: Input tensor (sparse or dense)
            training: Whether in training mode (for dropout)
        
        Returns:
            Output tensor after dense layer
        """
        if training and self.dropout > 0.:
            if self.sparse_inputs:
                x = sparse_dropout(x, 1 - self.dropout)
            else:
                x = F.dropout(x, self.dropout, training=training)
        
        if self.sparse_inputs:
            x = torch.sparse.mm(x, self.weight)
        else:
            x = torch.mm(x, self.weight)
        
        if self.bias is not None:
            x = x + self.bias
        
        return self.act(x)


class GraphConvolution(nn.Module):
    """Graph convolution layer.
    
    Args:
        input_dim: Input feature dimension
        output_dim: Output feature dimension
        num_supports: Number of support matrices (default: 1)
        dropout: Dropout rate (default: 0.)
        act: Activation function (default: F.relu)
        bias: Whether to use bias (default: False)
        sparse_inputs: Whether inputs are sparse tensors (default: False)
        featureless: Whether inputs are featureless (default: False)
    """
    def __init__(self, input_dim, output_dim, num_supports=1, dropout=0., act=F.relu, 
                 bias=False, sparse_inputs=False, featureless=False, **kwargs):
        super(GraphConvolution, self).__init__(**kwargs)
        
        self.input_dim = input_dim
        self.output_dim = output_dim
        self.num_supports = num_supports
        self.dropout = dropout
        self.act = act
        self.sparse_inputs = sparse_inputs
        self.featureless = featureless
        
        self.weights = nn.ParameterList([
            nn.Parameter(torch.FloatTensor(input_dim, output_dim))
            for _ in range(num_supports)
        ])
        
        if bias:
            self.bias = nn.Parameter(torch.FloatTensor(output_dim))
        else:
            self.register_parameter('bias', None)
        
        self.reset_parameters()
    
    def reset_parameters(self):
        for weight in self.weights:
            glorot_init(weight)
        zeros_init(self.bias)
    
    def forward(self, x, supports, training=True):
        """Forward pass.
        
        Args:
            x: Input features tensor (sparse or dense)
            supports: List of support matrices (sparse tensors)
            training: Whether in training mode (for dropout)
        
        Returns:
            Output tensor after graph convolution
        """
        if training and self.dropout > 0.:
            if self.sparse_inputs:
                x = sparse_dropout(x, 1 - self.dropout)
            else:
                x = F.dropout(x, self.dropout, training=training)
        
        supports_out = []
        for i in range(self.num_supports):
            if not self.featureless:
                if self.sparse_inputs:
                    pre_sup = torch.sparse.mm(x, self.weights[i])
                else:
                    pre_sup = torch.mm(x, self.weights[i])
            else:
                pre_sup = self.weights[i]
            
            support = torch.sparse.mm(supports[i], pre_sup)
            supports_out.append(support)
        
        output = sum(supports_out)
        
        if self.bias is not None:
            output = output + self.bias
        
        return self.act(output)


def sparse_dropout(x, keep_prob):
    """Dropout for sparse tensors.
    
    Args:
        x: Sparse tensor
        keep_prob: Probability to keep (1 - dropout_rate)
    
    Returns:
        Sparse tensor after dropout
    """
    if keep_prob >= 1.0:
        return x
    
    noise_shape = x._nnz()
    random_tensor = keep_prob + torch.rand(noise_shape, device=x.device)
    dropout_mask = torch.floor(random_tensor).type(torch.bool)
    
    indices = x._indices()[:, dropout_mask]
    values = x._values()[dropout_mask] / keep_prob
    
    return torch.sparse_coo_tensor(indices, values, x.shape, dtype=x.dtype, device=x.device)
