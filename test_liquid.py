import unittest

import torch

from liquid_transfer import LiquidAdapter


class LiquidTests(unittest.TestCase):
    def test_initial_identity_and_finite_gradients(self):
        for temporal in (True, False):
            model = LiquidAdapter(width=12, hidden=5, temporal=temporal)
            x = torch.randn(2, 19, 12, requires_grad=True)
            torch.testing.assert_close(model(x), x)
            model(x).square().mean().backward()
            for p in model.parameters():
                self.assertIsNotNone(p.grad)
                self.assertTrue(torch.isfinite(p.grad).all())

    def test_temporal_scan_matches_recurrence(self):
        model = LiquidAdapter(width=12, hidden=5)
        torch.nn.init.normal_(model.out.weight)
        x = torch.randn(2, 19, 12)
        z = model.norm(x)
        drive = torch.tanh(model.drive(z))
        tau = 0.25 + 7.75 * torch.sigmoid(model.tau(z))
        a = torch.exp(-1 / tau)
        state = torch.zeros(2, 5)
        states = []
        for t in range(x.shape[1]):
            state = a[:, t] * state + (1 - a[:, t]) * drive[:, t]
            states.append(state)
        expected = x + model.out(torch.stack(states, dim=1))
        torch.testing.assert_close(model(x), expected)

    def test_future_padding_does_not_change_prefix(self):
        model = LiquidAdapter(width=12, hidden=5)
        torch.nn.init.normal_(model.out.weight)
        x = torch.randn(1, 11, 12)
        padded = torch.cat([x, torch.randn(1, 7, 12)], dim=1)
        torch.testing.assert_close(model(x), model(padded)[:, :11])


if __name__ == "__main__":
    unittest.main()
