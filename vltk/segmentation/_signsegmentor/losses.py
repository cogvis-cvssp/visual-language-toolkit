# coding: utf-8
"""
Module to implement training loss
"""
import torch
from torch import Tensor, nn
from torch.autograd import Variable
from torch.nn import functional as F
from torch.nn.modules.loss import _Loss

from vltk.segmentation._signsegmentor.constants import PAD_ID, BEGIN_ID, IN_ID, OUT_ID


def set_loss_function(loss_name, weight: Tensor = None):
    if loss_name == "mse":
        return nn.functional.mse_loss
    elif loss_name == "xentropy":
        return XentLoss(pad_index=-100, smoothing=0.0, weight=weight)
    elif loss_name == "balanced_mse":
        return balenced_mse()
    elif loss_name is None:
        return None
    else:
        raise NotImplementedError(f"Loss function {loss_name} not implemented")


class balenced_mse(nn.Module):
    def __init__(self):
        super().__init__()
        self.mse_loss_fn = nn.MSELoss(reduction="none")

    def forward(self, logits, target):
        target = F.one_hot(target)
        loss = 0
        div = 0
        in_loss = self.mse_loss_fn(
            logits[target == IN_ID], target[target == IN_ID]
        ).mean()
        if not in_loss.isnan():
            loss += in_loss
            div += 1
        out_loss = self.mse_loss_fn(
            logits[target == OUT_ID], target[target == OUT_ID]
        ).mean()
        if not out_loss.isnan():
            loss += out_loss
            div += 1
        begin_loss = self.mse_loss_fn(
            logits[target == BEGIN_ID], target[target == BEGIN_ID]
        ).mean()
        if not begin_loss.isnan():
            loss += begin_loss
            div += 1

        if div == 0:
            div = 1
        loss /= div
        return loss


def repetition_penalty_loss(predicted_sequence):
    penalty = 0
    predicted_sequence = torch.max(predicted_sequence, dim=-1)
    for pred in predicted_sequence:
        value, count = torch.unique_consecutive(pred, return_counts=True)
        reps = count[value == BEGIN_ID]
        penalty += torch.sum(reps[reps > 1])
    return penalty


class XentLoss(nn.Module):
    """
    Cross-Entropy Loss with optional label smoothing
    """

    def __init__(self, pad_index: int, smoothing: float = 0.0, weight: Tensor = None):
        super().__init__()
        self.smoothing = smoothing
        self.pad_index = pad_index
        if self.smoothing <= 0.0:
            # standard xent loss
            self.criterion = nn.NLLLoss(ignore_index=self.pad_index, reduction="sum", weight=weight)
        else:
            # custom label-smoothed loss, computed with KL divergence loss
            self.criterion = nn.KLDivLoss(reduction="sum")

    def _smooth_targets(self, targets: Tensor, vocab_size: int):
        """
        Smooth target distribution. All non-reference words get uniform
        probability mass according to "smoothing".

        :param targets: target indices, batch*seq_len
        :param vocab_size: size of the output vocabulary
        :return: smoothed target distributions, batch*seq_len x vocab_size
        """
        # batch*seq_len x vocab_size
        smooth_dist = targets.new_zeros((targets.size(0), vocab_size)).float()
        # fill distribution uniformly with smoothing
        smooth_dist.fill_(self.smoothing / (vocab_size - 2))
        # assign true label the probability of 1-smoothing ("confidence")
        smooth_dist.scatter_(1, targets.unsqueeze(1).data, 1.0 - self.smoothing)
        # give padding probability of 0 everywhere
        if self.pad_index is not None:
            smooth_dist[:, self.pad_index] = 0
            # masking out padding area (sum of probabilities for padding area = 0)
            padding_positions = torch.nonzero(
                targets.data == self.pad_index, as_tuple=False
            )
            # pylint: disable=len-as-condition
            if len(padding_positions) > 0:
                smooth_dist.index_fill_(0, padding_positions.squeeze(), 0.0)
        return Variable(smooth_dist, requires_grad=False)

    # pylint: disable=arguments-differ
    def forward(self, logits, targets):
        """
        Compute the cross-entropy between logits and targets.

        If label smoothing is used, target distributions are not one-hot, but
        "1-smoothing" for the correct target token and the rest of the
        probability mass is uniformly spread across the other tokens.

        :param logits: output from a model
        :param targets: target indices
        :return:
        """
        log_probs = F.log_softmax(logits, dim=-1)

        if self.smoothing > 0:
            targets = self._smooth_targets(
                targets=targets.contiguous().view(-1), vocab_size=log_probs.size(-1)
            )
            # targets: distributions with batch*seq_len x vocab_size
            assert (
                log_probs.contiguous().view(-1, log_probs.size(-1)).shape
                == targets.shape
            )
        else:
            # targets: indices with batch*seq_len
            targets = targets.contiguous().view(-1)
        loss = self.criterion(
            log_probs.contiguous().view(-1, log_probs.size(-1)), targets
        )
        return loss