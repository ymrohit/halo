# Optional stock-backend check

This CPU diagnostic compares Qwen’s regular Hugging Face tokenizer, Halo’s optional locked Gigatoken 0.9.0 backend and the candidate on 1,047 public technical-document paragraphs. It uses the same public `human-docs` text in the pinned stock checkout, a fresh process and dataset cache for every run, and three rotated method orders on one CPU. The timed code is Halo’s `tokenize_dataset` call, including backend equivalence checks. The script verifies the full IDs and masks after each run. [All nine results](../evidence/off-workload.json)

Use the benchmark Python dependencies, the optional `gigatoken==0.9.0` extra, and an empty `SCRATCH` directory. Run from the root of the candidate checkout. Select a permitted CPU in place of 1 if needed.

```sh
git worktree add --detach "$SCRATCH/stock" 2e91de0e3aab1387d608845ecc3ec119c7924775
hf download Qwen/Qwen3-4B-Instruct-2507 config.json tokenizer_config.json tokenizer.json vocab.json merges.txt --revision cdbee75f17c01a7cc42f958dc650907174af0554 --local-dir "$SCRATCH/qwen"
python competition/diagnostics/backend_sweep.py "$SCRATCH" "$PWD" "$SCRATCH/result.json" --cpu 1
```

The primary six-repeat benchmark uses its standard `hf` backend and all 100,000 FineWeb-Edu documents. Its result is preserved in `competition/evidence/repeat/result.json`.
