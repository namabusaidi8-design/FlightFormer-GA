import numpy as np
import torch

from src.flightformer2 import FlightFormer
from src.fusion_modes import network, share


def test_gate_starts_with_equal_weights():
    for layers in (1, 2):
        net = network(14, layers, 16, .3)
        assert np.allclose(share(net, np.random.default_rng(0).normal(size=(50, 14)).astype(np.float32)), .5)


def test_embedding_leads_to_the_same_prediction():
    model = FlightFormer([5, 7], [[0, 1], [2]], temporal=True, dropout=0.).eval()
    batch = (torch.randint(0, 5, (6, 2)), torch.randn(6, 3), torch.randn(6, 4, 8), torch.randn(6, 4, 3))
    e = model.embed(*batch)
    assert e.shape == (6, 128)
    assert torch.allclose(model.head[2:](e), model(*batch))
