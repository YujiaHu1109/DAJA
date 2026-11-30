import torch


def adapter_state(model):
    return {n: p.detach().cpu() for n, p in model.named_parameters() if p.requires_grad}


def load_adapter(model, state):
    expected = {n: p for n, p in model.named_parameters() if p.requires_grad}
    if set(state) != set(expected):
        raise ValueError("Adapter key mismatch")
    with torch.no_grad():
        for name, p in expected.items():
            if state[name].shape != p.shape:
                raise ValueError(f"Adapter shape mismatch for {name}")
            p.copy_(state[name].to(p))
