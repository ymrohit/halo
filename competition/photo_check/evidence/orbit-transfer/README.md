# External transfer to ORBIT test photographers

For each eligible clean-scene video in ORBIT’s test split, we selected one frame marked target absent and one frame with every quality flag explicitly false. Each frame per class minimizes SHA-256 of the salt `halo-orbit-test-finalist-v1/` and the original filename. The previous exploratory test used a different adapter on ORBIT validation. The 16 test contributors have no overlap with the five earlier validation contributors. JPEG identity checks found zero matches with the 122 earlier ORBIT frames or 23,713 prior VizWiz fingerprints. [ORBIT annotation release](https://github.com/microsoft/ORBIT-Dataset/tree/4ef170261699af1e7abf30ea145855cb87abb80e) · [Massiceti et al., ORBIT frame data, CC BY 4.0](https://doi.org/10.25383/city.14294597)

The question was “What is the object I am trying to show?” Each model received the same mixed batches of four images and its 61 highest scores generated alerts. Each score was the maximum across the unchanged six class-corrected issue scores. Hash-derived frame IDs provided a shared tie order. A photo selected with its target missing can support an instruction to bring that target into frame. ORBIT’s six other issue fields are null on all 154 missing-target frames. The strict sensitivity measure requiring an explicitly positive defect flag is therefore uninformative and returned zero for both models. ORBIT supplies no rotation label. Recomputing selections across 10,000 paired photographer-cluster bootstrap draws gives the reported intervals. The advance criterion required more supported instructions and fewer all-clear interruptions, with both intervals excluding zero. Only the second outcome improved. The equal numbers of clear and missing-target frames were chosen by design. These video frames were sampled independently of any retake prompt. [Per-arm counts and uncertainty](result.json)

The compact replay archive contains only per-frame scores, labels, hashes, source byte ranges and code. It includes neither image pixels nor model weights. The archive rebuilds the aggregate results on CPU:

```bash
unzip -q competition/photo_check/evidence/orbit-transfer/replay.zip -d /tmp/halo-orbit-test
cd /tmp/halo-orbit-test
python analyze.py scores.json --output replayed.json
```

To rescore, mount the selected adapter at `/adapter` in the official Halo Hopper image. Run `python worker.py` in the extracted directory on one H200. It fetches 308 ORBIT JPEG byte ranges, verifies their source CRCs and SHA-256 hashes, loads the pinned Google weights, and emits one `ORBIT_SCORE` line per image with the adapter disabled and enabled. The recorded compute used 89 provider-running seconds and two billed minutes ($0.166666). [Replay archive](replay.zip) · [Checksums and hardware](result.json)
