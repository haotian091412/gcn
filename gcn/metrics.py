import torch
import torch.nn.functional as F


def masked_softmax_cross_entropy(preds, labels, mask):
    """Softmax cross-entropy loss with masking.
    
    Args:
        preds: Predictions (logits) from model, shape [N, C]
        labels: One-hot encoded labels, shape [N, C]
        mask: Boolean mask indicating which samples to use, shape [N]
    
    Returns:
        Mean loss over masked samples
    """
    loss = F.cross_entropy(preds, labels.argmax(dim=1), reduction='none')
    mask = mask.float()
    mask = mask / mask.mean()
    loss = loss * mask
    return loss.mean()


def masked_accuracy(preds, labels, mask):
    """Accuracy with masking.
    
    Args:
        preds: Predictions (logits) from model, shape [N, C]
        labels: One-hot encoded labels, shape [N, C]
        mask: Boolean mask indicating which samples to use, shape [N]
    
    Returns:
        Mean accuracy over masked samples
    """
    correct_prediction = (preds.argmax(dim=1) == labels.argmax(dim=1)).float()
    mask = mask.float()
    mask = mask / mask.mean()
    correct_prediction = correct_prediction * mask
    return correct_prediction.mean()
