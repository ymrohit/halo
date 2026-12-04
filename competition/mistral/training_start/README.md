# Time from raw FineWeb documents to the first optimizer update

On a single NVIDIA H200 with sixteen pinned logical CPUs, the median raw-data-to-update time was **59.32 s with stock Halo and 52.96 s with the finalist**. The difference in medians was **10.7% less elapsed time**. All three paired comparisons favored the finalist. The median paired saving was 6.44 s. [Raw measurements and hardware](../../writeup/evidence/training-start.json)

## Measured recipe

The jobs trained one real LoRA optimizer step on the pretrained Ministral 3 3B Instruct BF16 language model within its native multimodal checkpoint. Halo prepared 100,000 FineWeb-Edu documents, truncated each document at 512 tokens, held out 1,000 documents, loaded the checkpoint from worker-local disk, and trained a minibatch of one. Network asset downloads took 44.30 seconds before the comparisons. Model loading, CUDA startup, and both Python processes fall inside each measurement. Mistral Small 4 and the checkpoint-native tokenizer emitted identical data on all 100,000 truncated documents, so the timed launches used the official Mistral Small 4 tokenizer. [Pinned model revision](https://huggingface.co/mistralai/Ministral-3-3B-Instruct-2512-BF16/tree/ef287ce8b4b5f858eaf679e9d6402265beb8624f)

## Individual launches

| Launch | Source | Preparation process, s | Trainer launch through synchronized update, s | Total, s | Step-one logged loss |
| ---: | --- | ---: | ---: | ---: | ---: |
| 1 | stock | 36.122 | 23.038 | 59.159 | 2.323897123336792 |
| 2 | final | 30.071 | 22.888 | 52.958 | 2.323897123336792 |
| 3 | final | 30.016 | 22.798 | 52.814 | 2.323897123336792 |
| 4 | stock | 36.511 | 22.805 | 59.316 | 2.323897123336792 |
| 5 | stock | 36.619 | 22.839 | 59.458 | 2.323897123336792 |
| 6 | final | 30.195 | 22.822 | 53.017 | 2.323897123336792 |

All launches yielded the same token IDs and attention masks in the same row order for each split. Both sides started from the same adapter value and produced a finite, nonzero optimizer update (observed maximum element changes 0.0001001–0.0001001). The checkpoint’s observed step-one losses ranged from 2.323897123336792 to 2.323897123336792. The updated adapter matrix had one identical hash in all six launches. [Step and artifact evidence](../../writeup/evidence/training-start.json)

## Interpretation and replay

This is a supplemental single-worker startup test on a smaller pretrained Mistral-family model. It covers raw dataset preparation through one update, with model and dataset files available locally. The official Mistral Small 4 tokenization and packed-preparation benchmarks measure different workloads on an RTX PRO 6000. The throughput of later training steps and the wall time of an entire training run would each require their own measurement.

The worker replay takes the public Halo baseline and an ephemeral Git bundle containing exactly the two local candidate commits. Run from the submission repository root on an authenticated Hugging Face account in a checkout whose Git history contains the measured finalist commit. The command provisions paid compute. [Protocol](protocol.md) · [Instrumentation](observe.py) · [Worker](worker.py) · [Job receipt](https://huggingface.co/jobs/YMRohit/6b12a441dccc34da944d29ae)

```sh
python competition/mistral/training_start/launch.py --repo . --flavor h200
hf jobs logs JOB_ID > /tmp/halo-training-start.log
python competition/mistral/training_start/analyze.py /tmp/halo-training-start.log JOB_ID /tmp/halo-training-start.json
```

The successful job completed, the two failed setup probes terminated, and the unused RTX request was canceled while queued. The HF durations total 15 H200 runtime minutes when each job is rounded up to the minute, approximately $1.25 at $5 per hour. Large inputs, weights, caches, and checkpoints stayed on temporary worker disks. [Job receipts](../../writeup/evidence/training-start-jobs.json) · [HF Jobs pricing](https://huggingface.co/docs/hub/en/jobs-pricing)
