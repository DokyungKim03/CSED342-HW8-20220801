"""Public checks for Problem 2. Some fail until the related TODO is complete."""
import unittest
import torch
from model import GPT, Block, CausalSelfAttention, get_batch, causal_lm_loss, generate
from model_config import GPTConfig, BASELINE_SMALL_PARAMETERS, check_model_rules

class ModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        torch.manual_seed(2026)

    def test_config_and_parameter_count(self):
        cfg = GPTConfig()
        model = GPT(cfg)
        self.assertEqual(cfg.vocab_size, 512)
        self.assertEqual(check_model_rules(model, cfg, 'model')[1], BASELINE_SMALL_PARAMETERS)
        self.assertIs(model.wte.weight, model.lm_head.weight)

    def test_2a_attention_shape_and_mask(self):
        cfg = GPTConfig()
        attention = CausalSelfAttention(cfg).eval()
        x = torch.randn(2, 7, cfg.n_embd)
        other = x.clone()
        other[:, 4:] += torch.randn_like(other[:, 4:])
        with torch.no_grad():
            y, z = attention(x), attention(other)
        self.assertEqual(y.shape, x.shape)
        self.assertTrue(torch.isfinite(y).all())
        torch.testing.assert_close(y[:, :4], z[:, :4], atol=1e-5, rtol=1e-5)
        self.assertFalse(torch.allclose(y[:, 4:], z[:, 4:]))

    def test_2b_block(self):
        cfg = GPTConfig()
        block = Block(cfg).eval()
        x = torch.randn(2, 5, cfg.n_embd)
        with torch.no_grad():
            y = block(x)
        self.assertEqual(y.shape, x.shape)
        self.assertTrue(torch.isfinite(y).all())
        torch.testing.assert_close(y.mean(dim=-1), torch.zeros_like(y[..., 0]), atol=1e-5, rtol=0)
        self.assertFalse(torch.allclose(y, x))

    def test_2c_forward(self):
        model = GPT(GPTConfig()).eval()
        x = torch.randint(512, (2, 8))
        z = x.clone(); z[:, 5:] = (z[:, 5:] + 1) % 512
        with torch.no_grad():
            a, b = model(x), model(z)
        self.assertEqual(tuple(a.shape), (2, 8, 512))
        self.assertTrue(torch.isfinite(a).all())
        torch.testing.assert_close(a[:, :5], b[:, :5], atol=1e-5, rtol=1e-5)

    def test_2d_loss(self):
        scores = torch.zeros(2, 4, 512, requires_grad=True)
        targets = torch.tensor([[0, 1, 300, 511], [20, 4, 312, 1]])
        loss = causal_lm_loss(scores, targets)
        self.assertEqual(loss.ndim, 0)
        self.assertAlmostEqual(loss.item(), torch.log(torch.tensor(512.)).item(), places=5)
        loss.backward()
        self.assertIsNotNone(scores.grad)

    def test_2e_generation(self):
        model = GPT(GPTConfig()).eval()
        prompt = torch.randint(512, (2, 5))
        generated = generate(model, prompt, max_new_tokens=3, temperature=0)
        self.assertEqual(tuple(generated.shape), (2, 8))
        torch.testing.assert_close(generated[:, :5], prompt)
        self.assertTrue(((generated >= 0) & (generated < 512)).all())

    def test_batch_alignment(self):
        x, y = get_batch(torch.arange(512), 3, 8)
        torch.testing.assert_close(x + 1, y)

if __name__ == '__main__':
    unittest.main()
