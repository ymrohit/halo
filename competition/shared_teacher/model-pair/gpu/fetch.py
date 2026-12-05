"""Stream only committed genuine paired tensor ranges, never a whole checkpoint."""

from concurrent.futures import ThreadPoolExecutor
import hashlib, json, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from probe import PINS, get, table


def fetch(scratch):
    pins = list(PINS)
    with ThreadPoolExecutor(2) as pool:
        maps = list(pool.map(table, pins))
    layer = "model.layers.14."
    expert = "mlp.experts."
    selections = [
        ("q_projection", layer + "self_attn.q_proj.weight", None, None),
        ("o_projection", layer + "self_attn.o_proj.weight", None, None),
        ("embeddings", "model.embed_tokens.weight", 65024, 2048),
        ("output_rows", "lm_head.weight", 65024, 2048),
        ("all_down_scales", layer + expert + "down_proj_scales", None, None),
        ("router", layer + "mlp.router.weight", None, None),
        ("norm", layer + "input_layernorm.weight", None, None),
        ("sinks", layer + "self_attn.sinks", None, None),
    ]
    for label in (
        "gate_up_proj_blocks",
        "down_proj_blocks",
        "gate_up_proj_scales",
        "down_proj_scales",
        "gate_up_proj_bias",
        "down_proj_bias",
    ):
        selections.append((label, layer + expert + label, 7, 1))
    manifest = []
    jobs = []
    for slug, key, row, count in selections:
        a = maps[0][key]
        assert a[2:] == maps[1][key][2:]
        _, _, whole, dt, shape = a
        if row is None:
            off = 0
            size = whole
            ss = shape
        else:
            stride = whole // shape[0]
            off = row * stride
            size = count * stride
            ss = [count, *shape[1:]]
        info = dict(
            slug=slug,
            tensor=key,
            shape=shape,
            selected_shape=ss,
            offset=off,
            bytes=size,
            total_tensor_bytes=whole,
            dtype=dt,
            source={},
        )
        manifest.append(info)
        for m, meta in zip(pins, maps):
            filename, start, *_ = meta[key]
            f = scratch / f"{slug}.{m}.raw"
            with f.open("wb") as writer:
                writer.truncate(size)
            for i in range(0, size, 4 << 20):
                n = min(4 << 20, size - i)
                jobs.append((m, filename, start + off + i, n, i, f))

    def part(job):
        model, file, start, n, local, output = job
        data = get(model, file, start, start + n)
        with output.open("r+b", buffering=0) as f:
            f.seek(local)
            f.write(data)

    with ThreadPoolExecutor(16) as pool:
        list(pool.map(part, jobs))
    for info in manifest:
        for m in pins:
            with (scratch / f"{info['slug']}.{m}.raw").open("rb") as f:
                info["source"][m] = hashlib.file_digest(f, "sha256").hexdigest()
    return dict(pins=PINS, tensors=manifest)


if __name__ == "__main__":
    s = Path(sys.argv[1])
    out = Path(sys.argv[2])
    out.write_text(json.dumps(fetch(s), indent=2) + "\n")
    print("Verified genuine paired slices", flush=True)
