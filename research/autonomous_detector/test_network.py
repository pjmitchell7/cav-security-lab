import io
import unittest
import torch
from network import Predictor, masked_mse, seed_everything


class NetworkTests(unittest.TestCase):
    def test_shapes_and_unknown_id(self):
        model = Predictor(5, 3, 2)
        output = model(torch.randn(4, 5), torch.tensor([0, 1, 2, 0]))
        self.assertEqual(tuple(output.shape), (4, 3))
        self.assertTrue(torch.isfinite(output).all())
        self.assertTrue((model.embedding.weight[0] == 0).all())

    def test_masked_fit(self):
        p = torch.tensor([[1., 2.], [99., 99.], [8., 8.]], requires_grad=True)
        y = torch.zeros_like(p)
        mask = torch.tensor([[True, False], [True, True], [False, False]])
        loss, count = masked_mse(p, y, mask, torch.tensor([1, 0, 1]))
        self.assertEqual(count, 1)
        self.assertEqual(loss.item(), 1.)
        loss.backward()
        self.assertEqual(p.grad[1].abs().sum().item(), 0.)
        zero, count = masked_mse(p, y, torch.zeros_like(mask), torch.ones(3, dtype=torch.long))
        self.assertEqual(count, 0)
        self.assertEqual(zero.item(), 0.)

    def test_repeat_and_save(self):
        def run():
            seed_everything(42)
            m = Predictor(5, 3, 2)
            opt = torch.optim.Adam(m.parameters(), lr=.001, weight_decay=.00001)
            x, y = torch.randn(4, 5), torch.randn(4, 3)
            ids = torch.tensor([0, 1, 2, 1])
            loss, _ = masked_mse(m(x, ids), y, torch.ones_like(y, dtype=torch.bool), ids)
            opt.zero_grad(); loss.backward(); opt.step()
            return m, x, ids
        first, x, ids = run()
        second, _, _ = run()
        self.assertTrue(torch.equal(first(x, ids), second(x, ids)))
        buffer = io.BytesIO()
        torch.save(first.state_dict(), buffer)
        buffer.seek(0)
        restored = Predictor(5, 3, 2)
        restored.load_state_dict(torch.load(buffer, weights_only=True))
        self.assertTrue(torch.equal(first(x, ids), restored(x, ids)))


if __name__ == '__main__':
    unittest.main()
