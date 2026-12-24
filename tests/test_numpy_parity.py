import unittest
import numpy as np
import torch

from models.cnn_dqn import CNNDQNAgent
from models.numpy_cnn import NumpyCNNDQNAgent
from models.export_weights import export_checkpoint_to_npz


class TestNumpyParity(unittest.TestCase):
    def test_pytorch_vs_numpy_inference(self):
        # 1. Load checkpoint into PyTorch model
        checkpoint = torch.load("models/dqn_checkpoint.pt", weights_only=False)
        pt_model = CNNDQNAgent()
        pt_model.load_state_dict(checkpoint["online_net"])
        pt_model.eval()

        # 2. Export to npz and load into Numpy model
        export_checkpoint_to_npz("models/dqn_checkpoint.pt", "models/weights.npz")
        np_model = NumpyCNNDQNAgent("models/weights.npz")

        # 3. Dummy input batch
        np.random.seed(42)
        dummy_np = np.random.randn(3, 1, 32, 32).astype(np.float32)
        dummy_pt = torch.from_numpy(dummy_np)

        with torch.no_grad():
            pt_out = pt_model(dummy_pt).numpy()

        np_out = np_model.predict(dummy_np)

        # 4. Check max difference
        diff = np.max(np.abs(pt_out - np_out))
        print(f"\nMax difference between PyTorch and NumPy inference: {diff:.6e}")
        self.assertLess(diff, 1e-4)


if __name__ == "__main__":
    unittest.main()
