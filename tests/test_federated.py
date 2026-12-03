import numpy as np
import torch

from flxai.federated import fedma_average, weighted_average
from flxai.models import build_model


def test_weighted_average():
    states = [{ "w": torch.tensor([1.0, 2.0]) }, { "w": torch.tensor([3.0, 4.0]) }]
    result = weighted_average(states, [1.0, 3.0])
    assert torch.allclose(result["w"], torch.tensor([2.5, 3.5]))


def test_fedma_recovers_permutation():
    np.random.seed(0)
    torch.manual_seed(0)
    base = build_model("dnn", 122, 5, variant="long", seed=0)
    X = np.random.randn(64, 122).astype("float32")
    reference = base.predict_proba(X)
    state = base.get_state()
    client = build_model("dnn", 122, 5, variant="long", seed=1)
    client_state = {key: value.clone() for key, value in state.items()}
    permutation_0 = np.random.permutation(160)
    permutation_1 = np.random.permutation(128)
    client_state["network.0.weight"] = client_state["network.0.weight"][permutation_0]
    client_state["network.0.bias"] = client_state["network.0.bias"][permutation_0]
    client_state["network.2.weight"] = client_state["network.2.weight"][permutation_1][:, permutation_0]
    client_state["network.2.bias"] = client_state["network.2.bias"][permutation_1]
    client_state["network.4.weight"] = client_state["network.4.weight"][:, permutation_1]
    client.set_state(client_state)
    assert np.abs(reference - client.predict_proba(X)).max() < 1e-5
    averaged = fedma_average(base, [client], [client_state], [1.0], X[:32])
    base.set_state(averaged)
    assert np.abs(reference - base.predict_proba(X)).max() < 1e-5
