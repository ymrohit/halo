# Optional check on technical prose

The 1,047 inputs are public paragraphs from the measured stock revision’s `human-docs` directory. The same source and candidate checkouts each run their own Halo preprocessing path. The sweep covers the stock Hugging Face and Gigatoken backends and the candidate’s Hugging Face path, in three balanced orders. Each call starts a fresh process, on one pinned CPU. Timings cover `tokenize_dataset`, including the optional backend’s built-in equivalence checks. The token IDs, attention masks, row order and the pinned tokenizer bytes enter the output checks. The main FineWeb benchmark uses the organizer-provided `hf` backend configuration.

From the candidate checkout, use an empty scratch directory and set `SCRATCH` to its absolute path. The scripts take installed benchmark dependencies matching `result.json`. The optional comparison also needs `gigatoken==0.9.0` and its declared Python dependencies. This reproduces the local diagnostic separately from the official judge command.

```sh
git worktree add --detach "$SCRATCH/stock" 2e91de0e3aab1387d608845ecc3ec119c7924775
hf download unsloth/Muse-Spark-Open-816B-A42B config.json tokenizer_config.json tokenizer.json --revision 49cade7b0c6ed297f0434229ac67eea5f9ae1220 --local-dir "$SCRATCH/spark"
hf download nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16 config.json tokenizer_config.json tokenizer.json --revision a9904d24bcc1d289a1950fa9d2b978c47cf903b9 --local-dir "$SCRATCH/nemotron"
python competition/diagnostics/backend_sweep.py "$SCRATCH" "$PWD" "$SCRATCH/diagnostic.json" --cpu 2
```

On hosts where CPU 2 is unavailable, pass a CPU allowed by `os.sched_getaffinity(0)`. After checking the JSON digests, the temporary caches and tokenizer downloads are reproducible. Remove the scratch working tree using `git worktree remove "$SCRATCH/stock"` before clearing your scratch directory.
