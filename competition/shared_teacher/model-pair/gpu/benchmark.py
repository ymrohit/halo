"""Verify real paired byte reconstruction, frozen teacher/adapter gradients, and hot CUDA copy controls."""

import argparse, hashlib, json, random, subprocess
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
import triton
from patch import Encoded, encode
from check import check


def hash_tensor(t):
    return hashlib.sha256(
        t.detach().contiguous().view(torch.uint8).cpu().numpy().tobytes()
    ).hexdigest()


def stats(values):
    return dict(
        p50_ms=float(np.median(values)),
        p10_ms=float(np.quantile(values, 0.1)),
        p90_ms=float(np.quantile(values, 0.9)),
        rounds_ms=values,
    )


def compare(bundle, views, endpoints):
    n = len(bundle)
    events = [torch.cuda.Event(enable_timing=True) for _ in range(2)]

    def segment_patch():
        for p, (w, _, _, _, _) in zip(bundle, views):
            p.apply(w)
        for p, (w, _, _, _, _) in zip(bundle, views):
            p.apply(w)

    def flat_patch():
        endpoints["patch"].apply(endpoints["work"])
        endpoints["patch"].apply(endpoints["work"])

    def d2d():
        endpoints["work"].copy_(endpoints["peer"])
        endpoints["work"].copy_(endpoints["regular"])

    def h2d():
        endpoints["work"].copy_(endpoints["h_peer"], non_blocking=True)
        endpoints["work"].copy_(endpoints["h_regular"], non_blocking=True)

    def splitd2d():
        for w, x, y, _, _ in views:
            w.copy_(y)
        for w, x, y, _, _ in views:
            w.copy_(x)

    methods = dict(
        coalesced_patch=flat_patch,
        separate_tensor_patch=segment_patch,
        contiguous_D2D_copy=d2d,
        separate_tensor_D2D_copy=splitd2d,
        pinned_H2D_copy=h2d,
    )
    for _ in range(3):
        for fn in methods.values():
            fn()
    torch.cuda.synchronize()
    graphs = {}
    for k, fn in methods.items():
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            fn()
        g.replay()
        torch.cuda.synchronize()
        graphs[k] = g
    timings = {k: [] for k in methods}
    eager = {k: [] for k in methods}
    rng = random.Random(55)
    for series in range(15):
        order = list(methods)
        rng.shuffle(order)
        for k in order:
            for mode, fn, out in [
                ("graph", graphs[k].replay, timings),
                ("eager", methods[k], eager),
            ]:
                events[0].record()
                for _ in range(3):
                    fn()
                events[1].record()
                events[1].synchronize()
                out[k].append(float(events[0].elapsed_time(events[1])) / 3)
    torch.cuda.synchronize()
    assert torch.equal(endpoints["work"], endpoints["regular"])
    return {
        "graph_round_trip": {k: stats(v) for k, v in timings.items()},
        "eager_round_trip": {k: stats(v) for k, v in eager.items()},
    }


def teacher_student(w, base, peer, patch, shape):
    gen = torch.Generator(device="cuda").manual_seed(734)
    m, n = shape
    x = torch.randn((16, n), generator=gen, device="cuda", dtype=torch.bfloat16)
    A0 = torch.randn((4, n), generator=gen, device="cuda") * 0.002
    B0 = torch.randn((m, 4), generator=gen, device="cuda") * 0.002

    def mat(buf, inputs):
        return F.linear(inputs, buf.view(torch.bfloat16).reshape(m, n))

    def run(student, teacher):
        xin = x.clone().requires_grad_()
        A = A0.clone().requires_grad_()
        B = B0.clone().requires_grad_()
        h = mat(student, xin).float() + F.linear(F.linear(xin.float(), A), B)
        loss = F.mse_loss(h, teacher.float())
        loss.backward()
        return (h.detach(), loss.detach(), xin.grad, A.grad, B.grad)

    with torch.no_grad():
        direct_teacher = mat(peer, x)
        before = mat(base, x)
        patch.apply(w)
        reconstructed_teacher = mat(w, x)
        patch.apply(w)
    expected = run(base, direct_teacher)
    actual = run(w, reconstructed_teacher)
    assert torch.equal(direct_teacher, reconstructed_teacher)
    assert all(torch.equal(v, u) for v, u in zip(expected, actual))
    assert all(t.detach().count_nonzero().item() > 0 for t in actual[2:])
    return dict(
        rows=16,
        m=m,
        k=n,
        rank=4,
        teacher="Safeguard GPU projection",
        student="regular frozen BF16 projection + rank4 FP32 trainable adapter",
        different_projection_output_elements=int(
            (before != direct_teacher).sum().item()
        ),
        projection_elements=before.numel(),
        student_teacher_loss=float(actual[1].item()),
        output_sha256=hash_tensor(actual[0]),
        teacher_output_sha256=hash_tensor(direct_teacher),
        input_grad_sha256=hash_tensor(actual[2]),
        lora_A_grad_sha256=hash_tensor(actual[3]),
        lora_B_grad_sha256=hash_tensor(actual[4]),
        gradient_l2=[float(t.norm().item()) for t in actual[2:]],
        maximum_output_loss_or_gradient_difference=0.0,
        schedule="teacher forward under no_grad, restore regular original bytes, student forward + backward; immutable weight throughout student forward/backward",
    )


def run(scratch, manifest):
    check()
    torch.set_num_threads(1)
    m = json.loads(manifest.read_text())
    pins = list(m["pins"])
    rows = m["tensors"]

    def packed(name):
        return np.concatenate(
            [
                np.memmap(scratch / f"{item['slug']}.{name}.raw", dtype="u1", mode="r")
                for item in rows
            ]
        )

    a, b = (packed(name) for name in pins)
    h1 = torch.from_numpy(a).pin_memory()
    h2 = torch.from_numpy(b).pin_memory()
    gpu_regular = h1.cuda()
    gpu_peer = h2.cuda()
    work = gpu_regular.clone()
    torch.cuda.synchronize()
    endpoints = dict(
        regular=gpu_regular, peer=gpu_peer, work=work, h_regular=h1, h_peer=h2
    )
    verified = []
    patches = []
    views = []
    at = 0
    for r in rows:
        n = r["bytes"]
        i = slice(at, at + n)
        p = Encoded.load(encode(a[i], b[i]).dump())
        dp = p.upload()
        part = work[i]
        assert p.a.hex() == r["source"][pins[0]] and p.b.hex() == r["source"][pins[1]]
        dp.apply(part)
        assert torch.equal(part, gpu_peer[i])
        assert hash_tensor(part) == p.b.hex()
        dp.apply(part)
        assert torch.equal(part, gpu_regular[i])
        assert hash_tensor(part) == p.a.hex()
        verified.append(
            dict(
                slug=r["slug"],
                bytes=n,
                changed_bytes=p.nonzero,
                mode="dense" if p.mode else "sparse32",
                groups=p.groups,
                device_patch_bytes=dp.device_bytes(),
                serialized_patch_bytes=len(p.dump()),
                bit_exact_both_ways=True,
            )
        )
        patches.append(dp)
        views.append((part, gpu_regular[i], gpu_peer[i], h1[i], h2[i]))
        at += n
    output = teacher_student(*views[0][:3], patches[0], rows[0]["selected_shape"])
    ep = Encoded.load(encode(a, b).dump())
    flat = ep.upload()
    endpoints["patch"] = flat
    flat.apply(work)
    assert torch.equal(work, gpu_peer)
    flat.apply(work)
    assert torch.equal(work, gpu_regular)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    before = torch.cuda.memory_allocated()
    flat.apply(work)
    flat.apply(work)
    torch.cuda.synchronize()
    temporary = torch.cuda.max_memory_allocated() - before
    print(
        "Real weights, forward, and backward verified; starting hot timing", flush=True
    )
    timed = compare(patches, views, endpoints)
    result = dict(
        device=torch.cuda.get_device_name(),
        torch=torch.__version__,
        cuda=torch.version.cuda,
        triton=triton.__version__,
        nvidia_smi=subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=driver_version,clocks.sm,clocks.mem,pstate,temperature.gpu",
                "--format=csv,noheader",
            ],
            text=True,
        ).strip(),
        pins=m["pins"],
        tensor_slices=verified,
        raw_bytes=len(a),
        coalesced_nonzero=ep.nonzero,
        per_tensor_device_patch_bytes=sum(p.device_bytes() for p in patches),
        coalesced_device_patch_bytes=flat.device_bytes(),
        coalesced_serialized_bytes=len(ep.dump()),
        coalesced_cuda_temporary_allocated_bytes=temporary,
        coalesced_both_exact=True,
        single_projection_distillation=output,
        **timed,
    )
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("scratch", type=Path)
    p.add_argument("result", type=Path)
    a = p.parse_args()
    r = run(a.scratch, Path(__file__).with_name("manifest.json"))
    a.result.write_text(json.dumps(r, indent=2) + "\n")
    print(
        "Complete",
        r["raw_bytes"],
        r["coalesced_device_patch_bytes"],
        [(k, round(v["p50_ms"], 5)) for k, v in r["graph_round_trip"].items()],
        flush=True,
    )
