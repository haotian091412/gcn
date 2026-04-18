from __future__ import division
from __future__ import print_function

import time
import argparse
import os
import sys

import torch
import torch.optim as optim
import numpy as np

# Add parent directory to path for imports
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from gcn.utils import (
    load_data, preprocess_features, preprocess_adj, 
    chebyshev_polynomials, sparse_mx_to_torch_sparse_tensor, numpy_to_torch
)
from gcn.models import GCN, MLP


def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(description='Graph Convolutional Networks in PyTorch')
    
    parser.add_argument('--dataset', type=str, default='cora',
                        help='Dataset string. Options: cora, citeseer, pubmed (default: cora)')
    parser.add_argument('--model', type=str, default='gcn',
                        help='Model string. Options: gcn, gcn_cheby, dense (default: gcn)')
    parser.add_argument('--learning_rate', type=float, default=0.01,
                        help='Initial learning rate (default: 0.01)')
    parser.add_argument('--epochs', type=int, default=200,
                        help='Number of epochs to train (default: 200)')
    parser.add_argument('--hidden1', type=int, default=16,
                        help='Number of units in hidden layer 1 (default: 16)')
    parser.add_argument('--dropout', type=float, default=0.5,
                        help='Dropout rate (1 - keep probability) (default: 0.5)')
    parser.add_argument('--weight_decay', type=float, default=5e-4,
                        help='Weight for L2 loss on embedding matrix (default: 5e-4)')
    parser.add_argument('--early_stopping', type=int, default=10,
                        help='Tolerance for early stopping (# of epochs) (default: 10)')
    parser.add_argument('--max_degree', type=int, default=3,
                        help='Maximum Chebyshev polynomial degree (default: 3)')
    parser.add_argument('--seed', type=int, default=123,
                        help='Random seed (default: 123)')
    parser.add_argument('--cuda', action='store_true', default=True,
                        help='Use CUDA if available (default: True)')
    parser.add_argument('--data_dir', type=str, default=None,
                        help='Data directory path (default: None, uses gcn/data/)')
    
    return parser.parse_args()


def set_seed(seed, cuda):
    """Set random seed for reproducibility."""
    np.random.seed(seed)
    torch.manual_seed(seed)
    if cuda and torch.cuda.is_available():
        torch.cuda.manual_seed(seed)


def train_epoch(model, optimizer, features, supports, labels, mask, is_gcn=True):
    """Train for one epoch.
    
    Args:
        model: The model to train
        optimizer: The optimizer
        features: Input features tensor
        supports: List of support matrices (for GCN)
        labels: Labels tensor
        mask: Mask tensor
        is_gcn: Whether model is GCN (needs supports)
    
    Returns:
        loss: Training loss
        acc: Training accuracy
    """
    model.train()
    optimizer.zero_grad()
    
    if is_gcn:
        logits = model(features, supports, training=True)
    else:
        logits = model(features, training=True)
    
    loss = model.get_loss(logits, labels, mask)
    acc = model.get_accuracy(logits, labels, mask)
    
    loss.backward()
    optimizer.step()
    
    return loss.item(), acc.item()


def evaluate(model, features, supports, labels, mask, is_gcn=True):
    """Evaluate the model.
    
    Args:
        model: The model to evaluate
        features: Input features tensor
        supports: List of support matrices (for GCN)
        labels: Labels tensor
        mask: Mask tensor
        is_gcn: Whether model is GCN (needs supports)
    
    Returns:
        loss: Evaluation loss
        acc: Evaluation accuracy
    """
    model.eval()
    
    with torch.no_grad():
        if is_gcn:
            logits = model(features, supports, training=False)
        else:
            logits = model(features, training=False)
        
        loss = model.get_loss(logits, labels, mask)
        acc = model.get_accuracy(logits, labels, mask)
    
    return loss.item(), acc.item()


def main():
    """Main training function."""
    args = parse_args()
    
    # Set device
    cuda = args.cuda and torch.cuda.is_available()
    device = torch.device('cuda' if cuda else 'cpu')
    print(f"Using device: {device}")
    
    # Set random seed
    set_seed(args.seed, cuda)
    
    # Determine data directory
    if args.data_dir is None:
        # Use the data directory relative to this file
        script_dir = os.path.dirname(os.path.abspath(__file__))
        args.data_dir = os.path.join(script_dir, 'data')
    
    # Load data
    print("Loading data...")
    adj, features, y_train, y_val, y_test, train_mask, val_mask, test_mask = load_data(
        args.dataset, data_dir=args.data_dir
    )
    
    # Preprocess features
    features = preprocess_features(features)
    
    # Preprocess adjacency matrix based on model type
    if args.model == 'gcn':
        supports = [preprocess_adj(adj)]
        num_supports = 1
        model_class = GCN
    elif args.model == 'gcn_cheby':
        supports = chebyshev_polynomials(adj, args.max_degree)
        num_supports = 1 + args.max_degree
        model_class = GCN
    elif args.model == 'dense':
        supports = [preprocess_adj(adj)]  # Not used for MLP
        num_supports = 1
        model_class = MLP
    else:
        raise ValueError('Invalid argument for model: ' + str(args.model))
    
    # Convert to PyTorch tensors
    print("Converting to PyTorch tensors...")
    features = sparse_mx_to_torch_sparse_tensor(features).to(device)
    supports = [sparse_mx_to_torch_sparse_tensor(support).to(device) for support in supports]
    
    y_train = torch.from_numpy(y_train.astype(np.float32)).to(device)
    y_val = torch.from_numpy(y_val.astype(np.float32)).to(device)
    y_test = torch.from_numpy(y_test.astype(np.float32)).to(device)
    
    train_mask = torch.from_numpy(train_mask.astype(np.float32)).to(device)
    val_mask = torch.from_numpy(val_mask.astype(np.float32)).to(device)
    test_mask = torch.from_numpy(test_mask.astype(np.float32)).to(device)
    
    # Create model
    print("Creating model...")
    input_dim = features.shape[1]
    output_dim = y_train.shape[1]
    
    if args.model == 'dense':
        model = model_class(
            input_dim=input_dim,
            output_dim=output_dim,
            hidden_dim=args.hidden1,
            dropout=args.dropout,
            weight_decay=args.weight_decay,
            sparse_inputs=True
        )
    else:
        model = model_class(
            input_dim=input_dim,
            output_dim=output_dim,
            hidden_dim=args.hidden1,
            dropout=args.dropout,
            weight_decay=args.weight_decay,
            num_supports=num_supports,
            sparse_inputs=True
        )
    
    model = model.to(device)
    
    # Create optimizer
    optimizer = optim.Adam(model.parameters(), lr=args.learning_rate)
    
    # Training loop
    print("Starting training...")
    cost_val = []
    best_val_loss = float('inf')
    best_epoch = 0
    
    for epoch in range(args.epochs):
        t = time.time()
        
        # Train
        is_gcn = args.model != 'dense'
        train_loss, train_acc = train_epoch(
            model, optimizer, features, supports, y_train, train_mask, is_gcn
        )
        
        # Validate
        val_loss, val_acc = evaluate(
            model, features, supports, y_val, val_mask, is_gcn
        )
        cost_val.append(val_loss)
        
        # Print results
        print("Epoch:", '%04d' % (epoch + 1), 
              "train_loss=", "{:.5f}".format(train_loss),
              "train_acc=", "{:.5f}".format(train_acc), 
              "val_loss=", "{:.5f}".format(val_loss),
              "val_acc=", "{:.5f}".format(val_acc), 
              "time=", "{:.5f}".format(time.time() - t))
        
        # Save best model
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_epoch = epoch
        
        # Early stopping
        if epoch > args.early_stopping and cost_val[-1] > np.mean(cost_val[-(args.early_stopping+1):-1]):
            print("Early stopping...")
            break
    
    print("Optimization Finished!")
    
    # Testing
    test_loss, test_acc = evaluate(
        model, features, supports, y_test, test_mask, is_gcn
    )
    print("Test set results:", 
          "loss=", "{:.5f}".format(test_loss),
          "accuracy=", "{:.5f}".format(test_acc))


if __name__ == '__main__':
    main()
