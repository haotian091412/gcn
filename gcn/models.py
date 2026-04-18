import torch
import torch.nn as nn
import torch.nn.functional as F

from gcn.layers import Dense, GraphConvolution
from gcn.metrics import masked_softmax_cross_entropy, masked_accuracy


class GCN(nn.Module):
    """Graph Convolutional Network.
    
    Args:
        input_dim: Input feature dimension
        output_dim: Output dimension (number of classes)
        hidden_dim: Hidden layer dimension (default: 16)
        dropout: Dropout rate (default: 0.5)
        weight_decay: L2 regularization weight (default: 5e-4)
        num_supports: Number of support matrices (default: 1)
        sparse_inputs: Whether inputs are sparse tensors (default: True)
    """
    def __init__(self, input_dim, output_dim, hidden_dim=16, dropout=0.5, 
                 weight_decay=5e-4, num_supports=1, sparse_inputs=True, **kwargs):
        super(GCN, self).__init__(**kwargs)
        
        self.input_dim = input_dim
        self.output_dim = output_dim
        self.hidden_dim = hidden_dim
        self.dropout = dropout
        self.weight_decay = weight_decay
        self.num_supports = num_supports
        self.sparse_inputs = sparse_inputs
        
        self.layers = nn.ModuleList()
        self.layers.append(
            GraphConvolution(
                input_dim=input_dim,
                output_dim=hidden_dim,
                num_supports=num_supports,
                dropout=dropout,
                act=F.relu,
                sparse_inputs=sparse_inputs
            )
        )
        self.layers.append(
            GraphConvolution(
                input_dim=hidden_dim,
                output_dim=output_dim,
                num_supports=num_supports,
                dropout=dropout,
                act=lambda x: x,
                sparse_inputs=False
            )
        )
    
    def forward(self, x, supports, training=True):
        """Forward pass.
        
        Args:
            x: Input features tensor
            supports: List of support matrices (sparse tensors)
            training: Whether in training mode
        
        Returns:
            Output logits
        """
        for i, layer in enumerate(self.layers):
            if i == 0:
                x = layer(x, supports, training=training)
            else:
                x = layer(x, supports, training=training)
        return x
    
    def predict(self, x, supports):
        """Make predictions.
        
        Args:
            x: Input features tensor
            supports: List of support matrices
        
        Returns:
            Softmax probabilities
        """
        self.eval()
        with torch.no_grad():
            logits = self.forward(x, supports, training=False)
            probs = F.softmax(logits, dim=1)
        return probs
    
    def get_loss(self, logits, labels, mask):
        """Calculate loss with L2 regularization.
        
        Args:
            logits: Model outputs (logits)
            labels: One-hot encoded labels
            mask: Boolean mask for training samples
        
        Returns:
            Total loss (cross entropy + L2 regularization)
        """
        loss = masked_softmax_cross_entropy(logits, labels, mask)
        
        if self.weight_decay > 0:
            for name, param in self.named_parameters():
                if 'weights' in name and 'layers.0' in name:
                    loss = loss + self.weight_decay * torch.sum(param ** 2)
        
        return loss
    
    def get_accuracy(self, logits, labels, mask):
        """Calculate accuracy.
        
        Args:
            logits: Model outputs (logits)
            labels: One-hot encoded labels
            mask: Boolean mask for samples
        
        Returns:
            Accuracy
        """
        return masked_accuracy(logits, labels, mask)


class MLP(nn.Module):
    """Multi-Layer Perceptron.
    
    Args:
        input_dim: Input feature dimension
        output_dim: Output dimension (number of classes)
        hidden_dim: Hidden layer dimension (default: 16)
        dropout: Dropout rate (default: 0.5)
        weight_decay: L2 regularization weight (default: 5e-4)
        sparse_inputs: Whether inputs are sparse tensors (default: True)
    """
    def __init__(self, input_dim, output_dim, hidden_dim=16, dropout=0.5, 
                 weight_decay=5e-4, sparse_inputs=True, **kwargs):
        super(MLP, self).__init__(**kwargs)
        
        self.input_dim = input_dim
        self.output_dim = output_dim
        self.hidden_dim = hidden_dim
        self.dropout = dropout
        self.weight_decay = weight_decay
        self.sparse_inputs = sparse_inputs
        
        self.layers = nn.ModuleList()
        self.layers.append(
            Dense(
                input_dim=input_dim,
                output_dim=hidden_dim,
                dropout=dropout,
                act=F.relu,
                sparse_inputs=sparse_inputs
            )
        )
        self.layers.append(
            Dense(
                input_dim=hidden_dim,
                output_dim=output_dim,
                dropout=dropout,
                act=lambda x: x,
                sparse_inputs=False
            )
        )
    
    def forward(self, x, training=True):
        """Forward pass.
        
        Args:
            x: Input features tensor
            training: Whether in training mode
        
        Returns:
            Output logits
        """
        for layer in self.layers:
            x = layer(x, training=training)
        return x
    
    def predict(self, x):
        """Make predictions.
        
        Args:
            x: Input features tensor
        
        Returns:
            Softmax probabilities
        """
        self.eval()
        with torch.no_grad():
            logits = self.forward(x, training=False)
            probs = F.softmax(logits, dim=1)
        return probs
    
    def get_loss(self, logits, labels, mask):
        """Calculate loss with L2 regularization.
        
        Args:
            logits: Model outputs (logits)
            labels: One-hot encoded labels
            mask: Boolean mask for training samples
        
        Returns:
            Total loss (cross entropy + L2 regularization)
        """
        loss = masked_softmax_cross_entropy(logits, labels, mask)
        
        if self.weight_decay > 0:
            for name, param in self.named_parameters():
                if 'weight' in name and 'layers.0' in name:
                    loss = loss + self.weight_decay * torch.sum(param ** 2)
        
        return loss
    
    def get_accuracy(self, logits, labels, mask):
        """Calculate accuracy.
        
        Args:
            logits: Model outputs (logits)
            labels: One-hot encoded labels
            mask: Boolean mask for samples
        
        Returns:
            Accuracy
        """
        return masked_accuracy(logits, labels, mask)
