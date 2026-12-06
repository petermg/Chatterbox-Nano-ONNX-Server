import tempfile
from pathlib import Path
from types import SimpleNamespace
import unittest
import numpy as np
import nano_helpers as h

class HelpersTests(unittest.TestCase):
    def test_v2_paths(self):
        with tempfile.TemporaryDirectory() as d:
            folder = Path(d)/'onnx'; folder.mkdir()
            for name, file in h.V2_GRAPHS.items():
                p = folder/file; p.touch()
                self.assertEqual(h.graph_path(d, name, 'q8', 'v2'), p)
    def test_owensong_fallback(self):
        with tempfile.TemporaryDirectory() as d:
            folder = Path(d)/'onnx'; folder.mkdir()
            p = folder/'embed_tokens_fp16.onnx'; p.touch()
            self.assertEqual(h.graph_path(d, 'embed_tokens', 'q4f16', 'owensong'), p)
            with self.assertRaises(FileNotFoundError):
                h.graph_path(d, 'language_model', 'q4f16', 'owensong')
    def test_cache_types_and_size(self):
        inputs = [SimpleNamespace(name=f'past_key_values.{i//2}.{i%2}', type='tensor(float16)' if i==0 else 'tensor(float)', shape=['batch',12,'past',64]) for i in range(24)]
        cache = h.empty_cache(SimpleNamespace(get_inputs=lambda:inputs), 1)
        self.assertEqual(len(cache),24)
        self.assertEqual(next(iter(cache.values())).shape,(1,12,0,64))
        self.assertEqual(next(iter(cache.values())).dtype,np.float16)
    def test_penalty(self):
        np.testing.assert_allclose(h.repetition_penalty(np.array([[2.,-2.,3.]]), np.array([[0,1]]), 2), [[1,-4,3]])
    def test_sampling(self):
        logits=np.array([[1.,4.,2.]])
        for greedy in (True,False):
            np.testing.assert_array_equal(h.sample_token(logits,np.random.default_rng(1),.8,1,.95,greedy),[[1]])

if __name__=='__main__': unittest.main()
