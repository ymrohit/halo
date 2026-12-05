# Switch between real GPT-OSS and Safeguard weights on one GPU

**A reversible GPU patch reproduced both releases byte for byte across 14 real weight views.** The test selected 92,499,968 bytes from each of the two pinned 20B releases. Keeping 30,021,033 bytes of GPU patch alongside the regular weights removed 62,478,935 bytes of second-model storage on these views (67.5%). On an RTX 4090, switching to Safeguard and back took a median **0.411 ms** with one packed allocation or **0.446 ms** with separate tensor launches. A full copy from pinned host memory took **9.677 ms** for the same round trip. Keeping the full peer in device memory and copying it to the active buffer took **0.399 ms**. Selecting a second already-resident model pointer can avoid copying entirely, at the cost of the entire second weight allocation. [Full timing and correctness evidence](results.json)

## Weight coverage and correctness

The test used complete layer 14 BF16 query and output projections, plus the complete router, input norm, attention sinks, and all down-projection scales from that layer. It also included every packed gate/up and down weight, scale and bias for expert 7, and 2,048 consecutive rows from each release's token embeddings and LM head. The manifest includes exact Hub repo revisions, shard ranges, source shapes, lengths, and SHA-256 for each pair. Selected down-projection scales for expert 7 overlap the larger scale tensor by 259,200 bytes, leaving **92,240,768 distinct source bytes per model**. These deliberately varied slices overweight dense BF16 tensors. Use the separate full-model measurement to assess the complete checkpoint. [Pinned source manifest](manifest.json) · [Regular release](https://huggingface.co/openai/gpt-oss-20b/tree/6cee5e81ee83917806bbde320786a8fb61efebee) · [Safeguard release](https://huggingface.co/openai/gpt-oss-safeguard-20b/tree/8a11e17b25c973a24099d4016bf2e17dd7ec1574)

Only 7,466,865 selected bytes differed. The operating GPU representation stores, for each changed 32-byte group, its group index, a 32-bit mask and the start of its packed XOR values. The CUDA kernel computes each changed byte’s rank in the mask, reads the XOR and updates that byte in place. Applying the same operation again restores the original value. The CPU encoder processes 1 MiB at a time. It switches to dense XOR when metadata would make a sparse patch bigger. It records the two source SHA-256 digests in a versioned 93-byte serialization header. With runtime scalar lengths there was one compiled sparse kernel and one dense kernel across all sizes in this test. [Format and implementation](patch.py)

For every view we compared reconstructed GPU bytes with a separate resident peer, copied back to verify SHA-256, applied the patch again and verified the original bytes and digest. The coalesced run repeated the forward and reverse comparisons. PyTorch’s CUDA allocator recorded **zero incremental bytes** inside a pair of pre-warmed coalesced kernel launches. This excludes the device-resident patch, model weights, JIT compilation, test-only reference clones, host encoding and CUDA graph setup. Peak host memory includes the sparse representation as well as the bounded encoding window.

A 16-row forward/backward test used the complete 4,096 × 2,880 BF16 query projection. We ran frozen Safeguard under no-grad, restored regular weights, and computed a student MSE loss with a trainable rank-4 FP32 adapter. All student outputs, teacher outputs, loss, input gradients and both LoRA gradients matched the separate-copy reference **exactly**, with nonzero gradients. The released models genuinely produce different activations here: **27,590 of 65,536** output elements differed. The round-trip test ran on real data for complete expert 7 but did not execute its expert FFN. [Forward/backward checks and output hashes](results.json)

## Timing on RTX 4090

Each timing contains two operations, regular → Safeguard → regular. Each of 15 seeded-order rounds measured three complete round trips using CUDA events. The table summarizes the CUDA graph medians. Full eager measurements and 10th/90th percentiles are recorded.

| Method | Median round trip | 10th–90th percentile |
|---|---:|---:|
| One coalesced device patch | 0.411 ms | 0.407–0.423 ms |
| Separate device patch per view | 0.446 ms | 0.436–0.477 ms |
| Contiguous device-to-device full copy | 0.399 ms | 0.393–0.493 ms |
| Separate device-to-device full copies | 0.427 ms | 0.419–0.457 ms |
| Contiguous pinned host-to-device full copy | 9.677 ms | 9.636–9.791 ms |

The first row assumes contiguous packed model storage; the second launches once per changed tensor in each direction. Input tensors must be contiguous, live on the selected CUDA device and match the recorded source bytes. The low-level hot kernel does not re-hash weights. Use only patches created from trusted/checksummed inputs. A caller must own the mutable buffers and synchronize all streams consuming them before switching. Keep student weights restored until all operations using saved student weights have finished, including backward. These timings exclude model forward, storage I/O, checkpoint export, and packing. [Benchmark code](benchmark.py)

## Reproduction

Run from this directory. Fetching uses NumPy, zstandard and requests. CUDA validation uses PyTorch 2.10.0+cu130, Triton and NumPy. The optional isolated Triton cache is reproducible. Both network reads are public; no credentials or hosted compute are required.

```bash
scratch=$(mktemp -d)
python fetch.py "$scratch" "$scratch/manifest.json"
cmp manifest.json "$scratch/manifest.json"
TRITON_CACHE_DIR="$scratch/triton" python check.py
CUBLAS_WORKSPACE_CONFIG=:4096:8 TRITON_CACHE_DIR="$scratch/triton" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python benchmark.py "$scratch" "$scratch/results.json"
```
