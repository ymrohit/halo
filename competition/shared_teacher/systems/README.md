# On-demand expert decoding

The full-device runner uses the released nibble and scale tensors and reconstructs the selected expert in BF16. A separate comparison used two real full-width experts with Halo’s native router. At 64 routed tokens it reduced peak training-block memory by 33.79% and increased median execution time by 3.8%. [Training-block data](halo-training-bench.json) · [Controls](summary.json) · [Decoder](expert_kernels.py)
