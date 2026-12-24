import os
import shutil
import torch
import numpy as np


def export_checkpoint_to_npz(
    checkpoint_path="models/dqn_checkpoint.pt",
    output_path="models/weights.npz",
    sync_api=True,
    api_output_path="api/weights.npz",
):
    checkpoint = torch.load(checkpoint_path, weights_only=False)
    state_dict = checkpoint["online_net"]

    numpy_weights = {}
    for key, val in state_dict.items():
        numpy_weights[key] = val.cpu().numpy()

    # Also store metadata
    if "valid_tickers" in checkpoint:
        numpy_weights["valid_tickers"] = np.array(checkpoint["valid_tickers"])
    if "window_size" in checkpoint:
        numpy_weights["window_size"] = np.array(checkpoint["window_size"])

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    np.savez_compressed(output_path, **numpy_weights)
    file_size_kb = os.path.getsize(output_path) / 1024.0
    print(f"Exported {len(numpy_weights)} layers/arrays to {output_path} ({file_size_kb:.1f} KB)")

    if sync_api and os.path.abspath(output_path) != os.path.abspath(api_output_path):
        os.makedirs(os.path.dirname(api_output_path), exist_ok=True)
        shutil.copy2(output_path, api_output_path)
        print(f"Synced weights to {api_output_path}")


if __name__ == "__main__":
    export_checkpoint_to_npz()
