"""The reported regime must be the gate that weighted the actual features."""
import torch
from torch.nn import functional as F

from config import ModelConfig
from model.multitask import MultiTaskVCformerTPA
from training.loss import MultiTaskLoss


def test_gate_diagnostics_and_optional_supervision():
    torch.manual_seed(912)
    config = ModelConfig()
    config.INPUT_DIM = 51
    model = MultiTaskVCformerTPA(config).eval()
    inputs = torch.randn(4, config.SEQ_LEN, config.INPUT_DIM)
    gate = []
    hook = model.adaptive_weighting.register_forward_pre_hook(
        lambda _, args: gate.append(args[1].detach().clone())
    )
    out = model(inputs)
    hook.remove()
    torch.testing.assert_close(out['regime_logits'].softmax(-1), gate[0])
    torch.testing.assert_close(out['regime_probs'], gate[0])
    assert torch.equal(out['regime_labels'], gate[0].argmax(-1))
    assert 'regime_head.weight' in model.state_dict()
    assert not model.regime_head.weight.requires_grad
    target = torch.tensor([0, 1, 2, 1])
    expected = F.cross_entropy(out['regime_logits'], target)
    actual = model.compute_loss({'x': inputs, 'regime_target': target}, config)['loss_regime']
    torch.testing.assert_close(actual, expected)
    actual.backward()
    assert model.regime_detector.classifier.weight.grad.abs().sum() > 0


def test_multitask_loss_uses_logits_and_accepts_probability_only_inputs():
    logits = torch.tensor([[-1., 3., 0.], [4., -1., 2.]])
    labels = torch.tensor([1, 2])
    loss = MultiTaskLoss(regime_loss_weight=1.)
    for key, value in [('regime_logits', logits), ('regime_probs', logits.softmax(-1))]:
        result, _ = loss({key: value}, {'regime_target': labels})
        torch.testing.assert_close(result, F.cross_entropy(logits, labels))
