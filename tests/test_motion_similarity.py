"""Protect partial family ordering and position-independent similarity."""
import numpy as np
import torch

from myo.motion_similarity import MotionSimilarity, canonical, rank_loss


def test_family_loss_detects_order_missing_from_identity_labels():
    d = torch.tensor([[0., .4, .2]], requires_grad=True)
    skill = torch.tensor([3])
    assert float(rank_loss(d, skill, 'identity').detach())==0.
    loss = rank_loss(d, skill, 'family')
    gradient, = torch.autograd.grad(loss, d)
    assert gradient[0, 1]>0 and gradient[0, 2]<0
    for objective in ('identity', 'family'):
        assert float(rank_loss(d, torch.tensor([0]), objective).detach())==0.


def test_similarity_is_position_invariant_without_removing_speed():
    torch.manual_seed(0)
    model = MotionSimilarity()
    h = torch.as_tensor(canonical())
    shifted = h.reshape(5, 16, 2).clone()
    shifted[:, :, 0] += .2  # 10 mm in native q/0.05 storage.
    with torch.no_grad():
        np.testing.assert_allclose(model(h, shifted.flatten(1)), np.ones(5), atol=1e-6)
        score = model(h[:, None].expand(-1, 5, -1).reshape(-1, 32), h.repeat(5, 1)).reshape(5, 5)
        assert bool(((score>=-1e-6)&(score<=1+1e-6)).all())
        assert float(score[3, 2])<float(score[3, 3])-1e-4
