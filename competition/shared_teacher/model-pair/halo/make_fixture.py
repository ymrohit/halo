"""Create two distinct tiny GPT-OSS checkpoints, identical tokenizers and supervised chat rows offline."""
import json
import sys
from pathlib import Path

import torch
import yaml
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import WhitespaceSplit
from transformers import GptOssConfig, GptOssForCausalLM, PreTrainedTokenizerFast

root=Path(sys.argv[1]).resolve();root.mkdir(exist_ok=True)
special=["<pad>","<bos>","<eos>","<unk>","<user>","<assistant>"]
wordlist=special+["item","record","compare","on","at","shelf","number","is","the","answer","label","and"]+[f"n{v}" for v in range(129)]
tk=Tokenizer(WordLevel(dict(zip(wordlist,range(len(wordlist)))),unk_token="<unk>"));tk.pre_tokenizer=WhitespaceSplit()
tokenizer=PreTrainedTokenizerFast(tokenizer_object=tk,bos_token="<bos>",eos_token="<eos>",pad_token="<pad>",unk_token="<unk>",additional_special_tokens=special[4:])
tokenizer.chat_template="{% for m in messages %}{{ '<' + m['role'] + '> ' + m['content'] + ' <eos> ' }}{% endfor %}{% if add_generation_prompt %}{{ '<assistant> ' }}{% endif %}"
for role,seed in (("student",31),("teacher",79)):
    torch.manual_seed(seed)
    cfg=GptOssConfig(vocab_size=len(wordlist),hidden_size=96,intermediate_size=96,num_hidden_layers=2,num_local_experts=4,
                     num_experts_per_tok=2,num_attention_heads=8,num_key_value_heads=2,head_dim=16,
                     layer_types=["sliding_attention","full_attention"],sliding_window=16,max_position_embeddings=256,
                     rope_parameters={"rope_type":"default","rope_theta":10000.0},attn_implementation="eager",
                     bos_token_id=1,eos_token_id=2,pad_token_id=0,router_aux_loss_coef=0.0)
    model=GptOssForCausalLM(cfg)
    for layer in model.model.layers:
        with torch.no_grad(): layer.self_attn.sinks.copy_(torch.linspace(-2.5,7,cfg.num_attention_heads))
    model.to(torch.bfloat16).save_pretrained(root/role,safe_serialization=True)
    tokenizer.save_pretrained(root/role)
data=root/"chat.jsonl"
with data.open("w") as out:
    for i in range(42):
        prompt=" ".join(f"item n{(i+3*j)%127} at shelf n{(i+5*j)%127}" for j in range(4+i%5))
        answer=f"the record is n{(i*7)%127} and the label is n{(i*11)%127}"
        out.write(json.dumps({"messages":[{"role":"user","content":prompt},{"role":"assistant","content":answer}]})+"\n")
config=dict(model_name_or_path=str(root/"student"),teacher_model=str(root/"teacher"),attn_implementation="eager",
          reset_sinks=False,train_sinks=False,use_peft=True,lora_r=4,lora_alpha=8,lora_dropout=0.0,
          lora_target_modules=["q_proj","k_proj","v_proj","o_proj"],moe_balancing="none",
          use_grouped_gemm=False,use_liger_kernel=False,
          distill_loss="kl_divergence",distill_alpha=.75,distill_temperature=1.,
          dataset=[str(data)],test_size=.1,conversation_field="messages",assistant_message_template="<assistant> ",
          train_on_completions_only=True,max_length=96,per_device_train_batch_size=2,per_device_eval_batch_size=2,
          gradient_accumulation_steps=1,learning_rate=.0005,lr_scheduler_type="constant",seed=42,data_seed=42,
          max_steps=4,output_dir=str(root/"out"),bf16=True,gradient_checkpointing=False,save_strategy="steps",save_steps=4,
          logging_steps=1,logging_first_step=True,eval_strategy="no",report_to="none",disable_tqdm=True,
          dataloader_num_workers=0,enable_efficiency_metrics=False)
(root/"train.yaml").write_text(yaml.safe_dump(config))
