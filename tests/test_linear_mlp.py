import torch
from model_arena.profiles.linear_mlp import LinearMLP
from model_arena.approximation import trajectory_loss


def test_zero_start_gradients_generalization_and_reload():
    torch.manual_seed(21)
    horizon = 20
    model = LinearMLP(4, horizon, 32)
    x = torch.randn(512, 4, 1)
    # The sign and size depend on two lags jointly.
    y = (x[:, -1] * x[:, -2]).view(-1, 1, 1, 1).expand(-1, horizon, 1, 1)
    inputs = x.asinh()
    with torch.no_grad():
        expected = model.linear(x.transpose(1, 2)).transpose(1, 2).unsqueeze(-1)
        torch.testing.assert_close(model(inputs), expected)
    opt = torch.optim.AdamW(model.parameters(), lr=.015)
    for step in range(160):
        opt.zero_grad()
        loss = trajectory_loss(model(inputs[:384]) - y[:384]).mean()
        loss.backward()
        if step == 1:
            for parameter in (model.linear.weight, model.correction[0].weight, model.correction[-1].weight):
                assert parameter.grad.isfinite().all() and parameter.grad.abs().sum() > 0
        opt.step()
    test = slice(384, None)
    error = trajectory_loss(model(inputs[test]) - y[test]).mean()
    # Compare with a fitted linear least-squares predictor on the same split.
    design = torch.cat([x.squeeze(-1), torch.ones(len(x), 1)], dim=1)
    coeff = torch.linalg.lstsq(design[:384], y[:384, 0, 0, :]).solution
    linear_error = trajectory_loss((design[test] @ coeff)[:, None, :, None] - y[test]).mean()
    assert error < linear_error * .5
    recovered = LinearMLP(4, horizon, 32)
    recovered.load_state_dict(model.state_dict())
    torch.testing.assert_close(recovered(inputs[test]), model(inputs[test]), rtol=0, atol=0)
