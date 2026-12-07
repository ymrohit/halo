# Explicit-defect follow-up on 25 fresh ORBIT photographers

The [first ORBIT transfer experiment](../orbit-transfer/README.md) found improved missing-target selection and fewer supported framing instructions. Other issue labels were null when the target was absent. We chose this follow-up after observing that result, froze the protocol before inference, and used 25 other contributors from the official ORBIT train partition for evaluation. Their images were withheld from both the adapter and the cheap supervised comparator. None of the 750 evaluation JPEGs matched any of 24,143 previously inspected VizWiz or ORBIT hashes. [Massiceti et al., ORBIT, CC BY 4.0](https://doi.org/10.25383/city.14294597) · [Authors’ annotations](https://github.com/microsoft/ORBIT-Dataset/tree/4ef170261699af1e7abf30ea145855cb87abb80e)

Include every contributor with 15 distinct eligible clean-scene videos assignable to five blur, five framing and five occlusion pairs. Assign videos by deterministic bipartite matching, ordering slots and candidate videos by SHA-256 with the salt `halo-orbit-explicit-v1/`. Choose the lowest salted filename hash from each class. Every video supplies one target-present frame with exactly one explicit issue and one all-clear frame. Held-out comparisons used the same six alerts per contributor and the same model prompt, class corrections and 70-token image limit as the first ORBIT test. The six largest warning scores win, with frame ID as tie-breaker. This balances the included contributors while restricting the study to people who recorded enough videos in all categories.

| Policy | Correctly named defects at 150 alerts | Alerts on clear frames |
|---|---:|---:|
| Original Gemma | 33 | 66 |
| Selected adapter | 52 | 48 |
| Negative Laplacian variance, always naming blur | 43 | 48 |
| Four-class image-statistics logistic regression | 29 | 66 |

The frozen comparison with base Gemma required intervals above zero for correct names and below zero for clean interruptions. It passed both. The tuned-minus-sharpness difference was uncertain. Human answerability was not independently rated. The outcome measures agreement with published photo-defect labels on a balanced sample, and nobody acted on a warning. The cheap trained control learned from 150 other frames by five validation contributors, using brightness, saturation, entropy and local edge statistics. [Paired contributor intervals, per-class counts and costs](result.json)

The [replay archive](replay.zip) contains no images or weights. From the repository root:

```bash
unzip -q competition/photo_check/evidence/orbit-explicit/replay.zip -d /tmp/halo-orbit-explicit
cd /tmp/halo-orbit-explicit
python analyze.py scores.json --output replayed.json
```

To rebuild the cheap controls from the public source images, install requests, NumPy, Pillow and scikit-learn, then run `python rebuild_control.py --output controls-rebuilt.json`. To rescore the two models on one H200, mount the selected adapter at `/adapter` in the official Halo Hopper image and run `python worker.py` from the extracted directory. The worker verifies each fetched frame against its frozen source CRC and SHA-256. The hosted run used 126 provider-running seconds and three billed H200 minutes ($0.249999).
