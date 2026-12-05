"""Regressions for batched raw-text tokenization and its dataset fallback."""

import pytest
from datasets import Dataset, Features, List, Value
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import WhitespaceSplit
from transformers import PreTrainedTokenizerFast

from halo.data.preprocessed.metadata import PreprocessingConfig
from halo.data.preprocessed.tokenization import tokenize_dataset


@pytest.fixture
def word_tokenizer():
    engine = Tokenizer(WordLevel({"[UNK]": 0, "[EOS]": 1, "red": 2, "blue": 3}, unk_token="[UNK]"))
    engine.pre_tokenizer = WhitespaceSplit()
    return PreTrainedTokenizerFast(tokenizer_object=engine, unk_token="[UNK]", eos_token="[EOS]")


@pytest.fixture
def config(tmp_path, monkeypatch):
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / "cache"))
    return PreprocessingConfig(
        model_name_or_path="local/words",
        text_field="text",
        mode="text",
        tokenizer_backend="hf",
        max_length=16,
        num_proc=1,
        append_eos=True,
    )


def test_existing_output_columns_retain_their_schema(word_tokenizer, config):
    features = Features(
        {"text": Value("string"), "input_ids": List(Value("bool")), "attention_mask": List(Value("int64"))}
    )
    dataset = Dataset.from_dict(
        {"text": ["red blue"], "input_ids": [[False]], "attention_mask": [[0]]}, features=features
    )
    result = tokenize_dataset(dataset, word_tokenizer, config)
    assert result.features["input_ids"] == features["input_ids"]
    assert result.features["attention_mask"] == features["attention_mask"]
    assert result[0] == {"input_ids": [True, True, True], "attention_mask": [1, 1, 1]}


def test_raw_batch_keeps_eos_and_order_after_blank_rows(word_tokenizer, config, monkeypatch):
    calls = []
    original = Tokenizer.encode_batch_fast

    def record_texts(engine, texts, *args, **kwargs):
        calls.append(list(texts))
        return original(engine, texts, *args, **kwargs)

    monkeypatch.setattr(Tokenizer, "encode_batch_fast", record_texts)
    texts = ["red blue", "", "blue", "red"]
    result = tokenize_dataset(Dataset.from_dict({"text": texts}), word_tokenizer, config)
    assert calls == [["red blue", "blue", "red"]]
    assert result.to_dict() == {
        "input_ids": [[2, 3, 1], [3, 1], [2, 1]],
        "attention_mask": [[1, 1, 1], [1, 1], [1, 1]],
    }
