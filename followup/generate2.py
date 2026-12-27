import json
import time
import numpy as np
import torch
import turning_point as tp
from transformers import AutoModelForCausalLM, AutoTokenizer
from pathlib import Path

start = time.monotonic()
name = "unsloth/Llama-3.2-1B-Instruct"
rev = "5a8abab4a5d6f164389b1079fb721cfab8d7126c"
tok = AutoTokenizer.from_pretrained(name, revision=rev, padding_side="left")
tok.pad_token = tok.eos_token
m = (
    AutoModelForCausalLM.from_pretrained(name, revision=rev, dtype=torch.float32)
    .to("cuda")
    .eval()
)
eos = m.generation_config.eos_token_id
eos = {eos} if isinstance(eos, int) else set(eos)
rows = [json.loads(x) for x in open("test_filtered.jsonl")]
assert len(rows) == 200
few = Path("few_shot_example_for_math.txt").read_text()
beta = torch.tensor(tp.GRID, device="cuda")


def curves(E, W, betas):
    e = torch.tensor(E - E.max(), device="cuda")
    w = torch.tensor(W, device="cuda")
    z = beta[:, None] * e + w.log()
    p = z.softmax(1)
    mu = (p * e).sum(1)
    c = beta.square() * (p * (e - mu[:, None]).square()).sum(1)
    s = z.logsumexp(1) - beta * mu
    return dict(T=1 / betas, C=c.cpu().numpy(), S=s.cpu().numpy())


orig = tp.curves_dos
tp.curves_dos = curves
out = Path("/kaggle/working")
settings = [
    (t, r)
    for r in range(2)
    for t in (0.1, 0.3, 0.5, 0.9, 1.1, 1.2, 1.3, 1.4, 0.2, 0.4, 0.6, 0.8)
]
(out / "design.json").write_text(
    json.dumps(
        dict(model=name, revision=rev, settings=settings, rows=len(rows), cap=96)
    )
)
with torch.inference_mode(), (out / "trajectories.jsonl").open("w") as f:
    for lo in range(0, len(rows), 4):
        if time.monotonic() - start > 16200:
            break
        inputs = tok(
            [few + x["problem"] for x in rows[lo : lo + 4]],
            padding=True,
            return_tensors="pt",
        ).to("cuda")
        for setting, (temp, rep) in enumerate(settings):
            seed = 110000 + lo * 100 + setting
            torch.manual_seed(seed)
            opts = (
                dict(do_sample=True, temperature=temp, top_k=0, top_p=1.0)
                if temp
                else dict(do_sample=False)
            )
            g = m.generate(
                **inputs,
                **opts,
                max_new_tokens=96,
                output_logits=True,
                return_dict_in_generate=True,
                pad_token_id=tok.pad_token_id,
            )
            for i, tokens in enumerate(
                g.sequences[:, inputs.input_ids.shape[1] :].tolist()
            ):
                stop = "cap"
                for j, t in enumerate(tokens):
                    if t in eos:
                        tokens = tokens[: j + 1]
                        stop = "eos"
                        break
                txt = tok.decode(tokens)
                if "Question 6:" in txt:
                    k = next(
                        j
                        for j in range(1, len(tokens) + 1)
                        if "Question 6:" in tok.decode(tokens[:j])
                    )
                    tokens = tokens[:k]
                    stop = "next_question"
                pos = []
                for j, t in enumerate(tokens):
                    if j >= 32 and j not in (47, 63, 79, 95):
                        continue
                    x = g.logits[j][i].float()
                    lp = x.log_softmax(-1)
                    a = x.cpu().numpy()
                    assert np.isfinite(a).all()
                    z = tp.turning_points(a)
                    if lo == i == j == setting == 0:
                        tp.curves_dos = orig
                        ref = tp.turning_points(a)
                        tp.curves_dos = curves
                        assert np.isclose(z["Tmelt"], ref["Tmelt"], rtol=0.004)
                        print("CPU/GPU reference", ref, z, flush=True)
                    pos.append(
                        dict(
                            step=j,
                            entropy=float(-(lp.exp() * lp).sum()),
                            logp=float(lp[t]),
                            **z,
                        )
                    )
                f.write(
                    json.dumps(
                        dict(
                            problem=lo + i,
                            seed=seed,
                            temperature=temp,
                            repeat=rep,
                            ids=tokens,
                            stop=stop,
                            positions=pos,
                        ),
                        allow_nan=False,
                    )
                    + "\n"
                )
            del g
            f.flush()
            print("Problems", lo, lo + 3, "setting", setting, flush=True)
