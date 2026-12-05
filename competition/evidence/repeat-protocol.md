# Independent Qwen timing check

Recorded before launching the follow-up job on 3 December 2026. The first RTX PRO 6000 job scored 1.874× for the fused patch, with a 40.96% noise margin. Stock timings ranged from 25.970 to 46.795 seconds.

Run the original fused patch against the same stock commit on a newly provisioned RTX PRO 6000 worker with empty caches. Use the unchanged Qwen tokenization row, its default warm-ups, and six measured repeats per side. Keep every timed launch.

Feature a gain of at least 70% only if all standard checks pass, the new run's own noise margin is at most 10%, and its median-throughput ratio is at least 1.70×. A smaller gain that clears a low noise margin supports reporting the smaller measurement. A second noisy result leaves the size of the Qwen gain unresolved. These thresholds govern our writeup. Halo uses its own published scoring rule. This test evaluates the original fused patch only.

## Replication of the compatible submission candidate

The first three-repeat measurement of the corrected commit `b18f4965` produced a raw 1.288× ratio with a 76.1% noise margin. Halo credited 1.000×. Before starting a second job, we chose one independent six-repeat comparison on the same eligible hardware. Keep both results in the report. Use a numerical speed claim for this candidate on Qwen only if all checks pass, the repeat’s noise margin is at most 10%, and its gain clears that margin. A noisier repeat leaves the case unresolved. This replication has its own source commit and decision, separate from the test of the earlier 1.874× claim.
