"""Validate the cached scorer with the released Halo placement, projector and native KL loss."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile


def main(tree):
    import torch
    import transformers
    from safetensors.torch import save_file
    from transformers import GptOssConfig
    from halo.model_loading.parallel.frozen_models import place_and_freeze
    from halo.trainers.hidden_state_forward import HiddenStateForwardMixin
    from halo.trainers.distillation.divergences import ProjectedTarget, projected_distillation_terms, forward_kl_loss
    from cache_control import CachedBackbone, input_key, load_cache_teacher

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        os.environ["GPT_CACHE_CONTROL"]=tmp
        os.environ["GPT_CACHE_MODE"]="cached"
        cfg=GptOssConfig(vocab_size=32,hidden_size=16,num_hidden_layers=1,num_attention_heads=2,num_key_value_heads=1,
                         head_dim=8,num_local_experts=2,num_experts_per_tok=1,intermediate_size=32,tie_word_embeddings=False)
        cfg.save_pretrained(root)
        torch.manual_seed(42)
        weight=torch.randn(32,16,dtype=torch.bfloat16)
        save_file({"lm_head.weight":weight},str(root/"head.safetensors"))
        (root/"model.safetensors.index.json").write_text(json.dumps({"weight_map":{"lm_head.weight":"head.safetensors"}}))
        (root/"targets").mkdir()
        ids=torch.tensor([[2,3,4]])
        inputs={"input_ids":ids,"attention_mask":torch.ones_like(ids),"use_cache":False}
        values=torch.randn(1,3,16,dtype=torch.bfloat16)
        torch.save(values,root/"targets"/(input_key(inputs)+".pt"))
        proxy=load_cache_teacher(root,dtype=torch.bfloat16)
        assert proxy.get_input_embeddings() is None and proxy.get_output_embeddings() is proxy.lm_head
        class Policy(torch.nn.Linear):
            @property
            def device(self):
                return self.weight.device
        policy=Policy(16,32,bias=False).to(torch.bfloat16)
        device=place_and_freeze(proxy,policy)
        module=HiddenStateForwardMixin()._resolve_projected_model(proxy)
        assert device==torch.device("cpu") and isinstance(module.backbone,CachedBackbone)
        hidden=module.backbone(**inputs).last_hidden_state
        positions=torch.tensor([0,1])
        projected=module.head.projector(None)
        rows=projected.head_inputs_at(hidden,positions)
        target=projected.project(*rows).detach()
        expected=values[0,:2]@weight.T
        assert torch.equal(target,expected)
        try: module.backbone(**(inputs|{"input_ids":torch.tensor([[2,3,5]])}))
        except KeyError: pass
        else: raise RuntimeError("Novel token sequence accepted")
        student=torch.randn(2,16,dtype=torch.bfloat16)
        outcomes=[]
        for project,input_rows in [(projected.project,rows),(lambda x:x,[expected])]:
            copy=Policy(16,32,bias=False).to(torch.bfloat16)
            copy.load_state_dict(policy.state_dict())
            opt=torch.optim.SGD(copy.parameters(),lr=.5)
            terms=projected_distillation_terms(copy,[student],[ProjectedTarget(forward_kl_loss,project,input_rows)],
                    torch.tensor([3,4]),1.,vocab=32,trains_cross_entropy=True)
            loss=(.25*terms[:,0]+.75*terms[:,1]).mean()
            loss.backward()
            grad=copy.weight.grad.detach().clone()
            opt.step()
            outcomes.append((loss.item(),grad,copy.weight.detach().clone()))
        assert outcomes[0][0]==outcomes[1][0] and all(torch.equal(outcomes[0][i],outcomes[1][i]) for i in (1,2))
        assert not torch.equal(outcomes[0][2],policy.weight)
        receipt={"torch":torch.__version__,"transformers":transformers.__version__,"device":str(device),
                 "training_path":"Halo projected_distillation_terms + CPU SGD, cached and explicit exact targets",
                 "input_embedding":None,"output_embedding_bytes_match":True,"novel_prefix_rejected":True,
                 "loss":outcomes[0][0],"gradient_and_updated_weight_bytes_match":True,
                 "updated_weight_sha256":hashlib.sha256(outcomes[0][2].view(torch.uint8).numpy()).hexdigest()}
        print(json.dumps(receipt))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("tree",type=Path)
    parser.add_argument("--extra",action="append",default=[])
    parser.add_argument("--fla-site",type=Path)
    a=parser.parse_args()
    sys.path.insert(0,str(a.tree.resolve()))
    sys.path.extend(a.extra)
    with tempfile.TemporaryDirectory() as tmp:
        if a.fla_site:
            for name in ("fla","liger_kernel","einops","opt_einsum","ninja","clearml","wandb"):
                item=a.fla_site/name
                if item.exists():
                    (Path(tmp)/name).symlink_to(item.resolve(),target_is_directory=True)
            sys.path.append(tmp)
        main(a.tree)
