# Inkling at 1,024 attended tokens and 200 updates

Three fresh stock/candidate pairs ran on the same H200 at seed 42. Relative to stock, median paired peak allocation fell **57.74%**. Median paired warm throughput changed **-3.05%** and complete process time changed **-1.51%**.

| Pair | Peak allocated GiB, stock / packed | Warm attended tokens/s, stock / packed | Complete seconds, stock / packed |
| --- | ---: | ---: | ---: |
| 1 | 53.63 / 22.66 | 941.9 / 934.7 | 270.35 / 251.42 |
| 2 | 53.63 / 22.66 | 960.3 / 930.9 | 257.34 / 253.46 |
| 3 | 53.63 / 22.66 | 965.0 / 927.6 | 256.47 / 253.91 |

Halo’s SFT renderer and canonical joiner produced 200 rows from pinned public GSM8K questions and worked answers. Every update attended exactly 1,024 tokens at batch one. Each launch saw the same 204,800 attended tokens and 115,646 supervised next-token labels. The official recorder independently recovered every input row in order with zero label mismatches. Each paired run matched every recorded loss, gradient norm and optimizer-step count. All six final digests of the 240 trainable tensors agreed. [Full measurements](result.json) · [Per-update records](records.json.gz)

Each fresh process used eager attention, the organizer’s LoRA training config and the same CUDA environment on stock and candidate. The decoder opt-in has no effect on stock at the pinned base. Stock went first in pairs one and three. The process timers include loading, 200 updates and the final checksum. All runs share a warm model download cache and prebuilt training data. The recorder measures warm throughput from step six. Median reserved GPU memory measured **54.16 / 23.14 GiB**. These H200 measurements cover the named workload. A consumer GPU capacity claim needs a physical single-card run.

## Reproduce

In a full clone of this entry, check the files and two pinned Git revisions on CPU.

```bash
python competition/inkling_memory/scale/check.py
python competition/inkling_memory/scale/replay.py --check-history
```

Run the full comparison from the checkout in the organizer’s Hopper 1.3.0 image on one H200. Allow public Hub downloads and an ephemeral working directory for model and training files. The output directory must be new. The runner clones the local history into two temporary detached working trees and writes six small JSON records to the output directory. It stops on a mismatched pair.

```bash
python competition/inkling_memory/scale/replay.py --output ./inkling-scale-results
```

The experiment uses public Inkling Mini revision `fcd43a4241eb71e9f56f5f4d4bb125438cc613d9`, GSM8K revision `740312add88f781978c0658806c59bc2815b9866`, stock Halo `2e91de0e` and candidate `196b4072`. [Model revision](https://huggingface.co/thinkingmachines/Inkling-2-Mini/tree/fcd43a4241eb71e9f56f5f4d4bb125438cc613d9) · [Data revision](https://huggingface.co/datasets/openai/gsm8k/tree/740312add88f781978c0658806c59bc2815b9866)
