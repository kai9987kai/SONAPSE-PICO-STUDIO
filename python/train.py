"""Offline CPU distillation and PICO v1 compression. See docs/TRAINING.md."""
import argparse
import hashlib
import json
import math
import os
import platform
import struct
import tempfile
from datetime import datetime, timezone
from pathlib import Path

# Set before importing NumPy. Teacher rollout uses small matrix-vector products.
for library in ("OPENBLAS", "OMP", "MKL"):
    os.environ[library + "_NUM_THREADS"] = "1"

import numpy as np
import torch
import torch.nn.functional as F

from ascent import pico
from ascent.env import GridWorld
from ascent.policy import GRUAgent

WEIGHTS = ("w_ih", "w_hh", "head_w")
TRAIN_START, VALID_START = 10_000, 1_500_000
BATCH = 16
ROOT = Path(__file__).resolve().parents[1]


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def save(path, raw):
    """Replace complete files only. A previous checkpoint survives interruption."""
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
        tmp.write(raw)
    Path(tmp.name).replace(path)


def read_bounded(path, limit):
    with path.open("rb") as src:
        data = src.read(limit + 1)
    if len(data) > limit:
        raise ValueError(f"{path.name} exceeds {limit} bytes")
    return data


def unique(items):
    if len(dict(items)) != len(items):
        raise ValueError("duplicate JSON key")
    return dict(items)


def decode(raw):
    """Bound work and enforce the GridWorld contract before ASCENT decoding."""
    if raw[:8] != b"PICO\x01\0\0\0" or len(raw) < 44:
        raise ValueError("expected PICO v1 with flags=0")
    length = int.from_bytes(raw[8:12], "little")
    if length > 65536 or hashlib.sha256(raw[:-32]).digest() != raw[-32:]:
        raise ValueError("bad header length or checksum")
    try:
        hdr = json.loads(raw[12:12+length].decode(), object_pairs_hook=unique)
        cfg = hdr["model"]
        h = cfg["hidden"]
        if (cfg["kind"] != "gru" or type(cfg["in_dim"]) is not int or cfg["in_dim"] != 55 or type(h) is not int
                or not 1 <= h <= 512 or cfg.get("n_act", 4) != 4 or cfg.get("out_dim", 4) != 4):
            raise ValueError("requires a GridWorld GRU 55 -> 4 with 1 to 512 hidden units")
        shapes = dict(zip(pico.GRU_TENSORS, [[3*h,55], [3*h,h], [1,3*h], [1,3*h], [4,h], [1,4]]))
        spans = []
        for tensor in hdr["tensors"]:
            if tensor["shape"] != shapes.pop(tensor["name"]) or not all(type(x) is int for x in tensor["shape"]):
                raise ValueError("dimension mismatch")
            if ("scale" in tensor) != (tensor["dtype"] in ("i4", "i8")):
                raise ValueError("unexpected or missing scale")
            for part in [tensor] + ([tensor["scale"]] if "scale" in tensor else []):
                start, size = part["offset"], part["nbytes"]
                if type(start) is not int or type(size) is not int or start < 0 or size <= 0:
                    raise ValueError("invalid tensor bounds")
                spans.append((start, start + size))
        spans.sort()
        if shapes or any(a[1] > b[0] for a,b in zip(spans, spans[1:])):
            raise ValueError("missing or overlapping tensors")
        _, arrays = pico.parse_v1(raw)
    except (KeyError, TypeError, IndexError, RecursionError) as exc:
        raise ValueError("invalid v1 GRU metadata") from exc
    if any(not np.isfinite(w).all() or abs(w).max() > 1e4 for w in arrays.values()):
        raise ValueError("nonfinite or out-of-range training parameters")
    return arrays


def project(teacher, width):
    """Keep coupled r,z,n coordinates of the units with largest head column norm."""
    h = teacher["w_hh"].shape[1]
    if not 1 <= width <= h:
        raise ValueError(f"student width must be in 1..{h}")
    cols = np.sort(np.argsort(-np.linalg.norm(teacher["head_w"], axis=0), kind="stable")[:width])
    rows = np.concatenate([cols + k*h for k in range(3)])
    return {"w_ih": teacher["w_ih"][rows], "w_hh": teacher["w_hh"][rows][:,cols],
            "b_ih": teacher["b_ih"][:,rows], "b_hh": teacher["b_hh"][:,rows],
            "head_w": teacher["head_w"][:,cols], "head_b": teacher["head_b"].copy()}


def prune(arrays, fraction):
    result = {k: w.copy() for k,w in arrays.items()}
    for name in WEIGHTS:
        w = result[name]
        order = np.argsort(abs(w).ravel(), kind="stable")
        w.flat[order[:int(fraction * w.size)]] = 0
    return result


def encode(arrays, bits):
    cfg = {"kind": "gru", "in_dim": 55, "hidden": arrays["w_hh"].shape[1]}
    with np.errstate(over="raise", divide="raise", invalid="raise"):
        return pico.write_v1(arrays, cfg, bits=bits, bias_dtype="f32" if bits == 32 else "f16")


def collect(teacher, seeds, noise, rng):
    shape = (len(seeds), 60)
    x = np.zeros((*shape, 55), np.float32)
    y = np.zeros((*shape, 4), np.float32)
    mask = np.zeros(shape, bool)
    layouts = []
    policy = GRUAgent(teacher)
    for i, seed in enumerate(seeds):
        env = GridWorld(seed)
        layouts.append(env.fingerprint())
        policy.reset()
        while not env.done:
            obs = env.obs()
            action = policy.step(obs)[0]
            j = env.t
            if noise:
                flip = rng.random(50) < noise
                obs[:50][flip] = 1 - obs[:50][flip]
            x[i,j], y[i,j], mask[i,j] = obs, policy.logits[0], True
            env.step(action)
    sha = digest(x.astype("<f4").tobytes() + y.astype("<f4").tobytes() + mask.tobytes())
    return tuple(torch.from_numpy(a) for a in (x, y, mask)), layouts, sha


def forward(params, x, bits):
    # Straight-through gradients. ASCENT's actual encoder quantizer defines the forward values.
    def weight(k):
        w = params[k]
        if bits == 32:
            return w
        q = pico.fake_quant(w.detach().numpy(), bits if k in WEIGHTS else 16)
        return w + (torch.from_numpy(q) - w).detach()

    wi, wh, bi, bh, head, bias = map(weight, pico.GRU_TENSORS)
    h = x.new_zeros((len(x), wh.shape[1]))
    states = []
    for input_gates in F.linear(x, wi, bi[0]).unbind(1):
        ir, iz, inn = input_gates.chunk(3, dim=1)
        hr, hz, hn = F.linear(h, wh, bh[0]).chunk(3, dim=1)
        r, z = torch.sigmoid(ir + hr), torch.sigmoid(iz + hz)
        h = z*h + (1-z)*torch.tanh(inn + r*hn)
        states.append(h)
    return F.linear(torch.stack(states, 1), head, bias[0])


def save_job(file, config, losses, params, opt):
    # Fixed-order numeric tensors only. No pickle, archive or arbitrary class loading.
    header = json.dumps({"config": config, "losses": losses}, allow_nan=False).encode()
    blocks = [b"KD01", struct.pack("<I", len(header)), header]
    for name in pico.GRU_TENSORS:
        p = params[name]
        state = opt.state[p]
        for t in (p, state["exp_avg"], state["exp_avg_sq"]):
            blocks.append(t.detach().numpy().astype("<f4").tobytes())
    payload = b"".join(blocks)
    save(file, payload + hashlib.sha256(payload).digest())


def load_job(file, config, params, opt):
    raw = read_bounded(file, 16 << 20)
    if raw[:4] != b"KD01" or hashlib.sha256(raw[:-32]).digest() != raw[-32:]:
        raise ValueError("invalid checkpoint or checksum")
    pos = 8 + int.from_bytes(raw[4:8], "little")
    if pos + 12 * sum(p.numel() for p in params.values()) + 32 != len(raw):
        raise ValueError("checkpoint dimensions do not match")
    meta = json.loads(raw[8:pos])
    if meta["config"] != config:
        raise ValueError("resume requires identical teacher, data, software and hyperparameters")
    losses = meta["losses"]
    if not 1 <= len(losses) <= 1000 or not all(math.isfinite(v) for v in losses):
        raise ValueError("invalid checkpoint history")
    for name in pico.GRU_TENSORS:
        p = params[name]
        values = np.frombuffer(raw, "<f4", 3*p.numel(), offset=pos).reshape(3, *p.shape).copy()
        if not np.isfinite(values).all() or np.min(values[2]) < 0:
            raise ValueError("invalid optimizer state")
        value, mean, sq = map(torch.from_numpy, values)
        p.detach().copy_(value)
        # Adam initializes moments with the parameter's strides. Reestablish the
        # same layout for projected columns so vectorized CPU rounding is stable.
        opt.state[p] = {"step": torch.tensor(float(len(losses) * math.ceil(config["train"]/BATCH))),
                        "exp_avg": torch.empty_like(p).copy_(mean),
                        "exp_avg_sq": torch.empty_like(p).copy_(sq)}
        pos += 12*p.numel()
    return losses


def fit(args, config, projected, dataset):
    params = {k: torch.nn.Parameter(torch.tensor(w)) for k,w in projected.items()}
    opt = torch.optim.Adam(params.values(), lr=args.lr, foreach=False)
    job = args.out / "checkpoint.bin"
    losses = load_job(job, config, params, opt) if args.resume else []
    if len(losses) > args.epochs:
        raise ValueError("epochs is a total; cannot rewind a checkpoint")
    for epoch in range(len(losses), args.epochs):
        order = np.random.default_rng([args.seed, epoch, 1]).permutation(args.train)
        total, count = 0., 0
        for start in range(0, args.train, BATCH):
            x, y, mask = (v[order[start:start+BATCH]] for v in dataset)
            opt.zero_grad()
            pred = forward(params, x, args.bits if args.qat else 32)[mask]
            target = y[mask]
            soft = F.kl_div(F.log_softmax(pred/2, dim=-1), F.softmax(target/2, dim=-1), reduction="batchmean")
            loss = 0.5*F.cross_entropy(pred, target.argmax(-1)) + 2*soft
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params.values(), 1., error_if_nonfinite=True)
            opt.step()
            total += loss.item()*len(pred)
            count += len(pred)
        losses.append(total/count)
        save_job(job, config, losses, params, opt)
        print(f"Epoch {epoch+1}/{args.epochs}   loss {losses[-1]:.6f}", flush=True)
    return {k:p.detach().numpy() for k,p in params.items()}, losses


def evaluate(raw, seeds, noise, trace_count=0):
    policy = GRUAgent(decode(raw))
    rows, observations, logits = [], [], []
    chunks = [struct.pack("<4sIII", b"PTRC", trace_count, 55, 4)]
    for index, seed in enumerate(seeds):
        env = GridWorld(seed, noise=noise)
        policy.reset()
        trace = []
        while not env.done:
            x = env.obs()
            a = int(policy.step(x)[0])
            y = policy.logits[0].copy()
            if not np.isfinite(y).all():
                raise ValueError("non-finite logits")
            observations.append(x)
            logits.append(y)
            if index < trace_count:
                trace.append(x.astype("<f4").tobytes()+y.astype("<f4").tobytes()+struct.pack("<I",a))
            env.step(a)
        rows.append([env.collected, env.t])
        if index < trace_count:
            chunks.append(struct.pack("<III", seed, env.t, int(env.success)))
            chunks.extend(trace)
    results = {
        "successes": sum(r[0] == 5 for r in rows),
        "meanCollected": float(np.mean([r[0] for r in rows])),
        "collectedAndStepsBySeed": rows,
    }
    return results, np.array(observations), np.array(logits), b"".join(chunks)


def replay(raw, stream):
    rows, obs, reference = stream
    policy = GRUAgent(decode(raw))
    p, mismatches, max_error = 0, 0, 0.
    for _, count in rows:
        policy.reset()
        for _ in range(count):
            mismatches += int(policy.step(obs[p])[0] != reference[p].argmax())
            max_error = max(max_error, float(abs(policy.logits[0]-reference[p]).max()))
            p += 1
    return {"steps": p, "actionMismatches": mismatches, "maxAbsLogitDifference": max_error}


def paired(rows, baseline):
    """Raw direction counts resolve paired binary differences without pooling steps."""
    wins = losses = 0
    for (a, _), (b, _) in zip(rows, baseline, strict=True):
        wins += (a == 5 and b < 5)
        losses += (b == 5 and a < 5)
    return {"wins": wins, "losses": losses, "ties": len(rows) - wins - losses,
            "successDifference": (wins-losses)/len(rows)}


def assess(models, args):
    seeds = range(VALID_START, VALID_START+args.eval)
    records = {}
    trace = b""
    for noise in sorted({0., args.noise}):
        results = {}
        controls = {}
        for name, raw in models.items():
            count = min(4, len(seeds)) if name == "student" and noise == 0 else 0
            row, x, y, ptrc = evaluate(raw, seeds, noise, count)
            if count:
                trace = ptrc
            if name in ("teacher", "student-fp32"):
                controls[name] = (row["collectedAndStepsBySeed"], x, y)
            for control, stream in controls.items():
                if name != control:
                    row["replayOn_" + control] = replay(raw, stream)
                    row["pairedVs_" + control] = paired(row["collectedAndStepsBySeed"], stream[0])
            results[name] = row
        records[str(noise)] = results
    return records, trace


def options(argv):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--teacher", type=Path, default=Path("models/ascent.pico"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--hidden", type=int, default=12)
    parser.add_argument("--bits", type=int, choices=[4,8,16,32], default=4)
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--train", type=int, default=64)
    parser.add_argument("--eval", type=int, default=24)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--lr", type=float, default=0.005)
    parser.add_argument("--noise", type=float, default=0.05)
    parser.add_argument("--prune", type=float, default=0.)
    parser.add_argument("--qat", action="store_true")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args(argv)
    if not (0 <= args.epochs <= 1000 and 1 <= args.train <= 4096 and 1 <= args.eval <= 1024
            and 0 <= args.seed < 2**32 and 0 <= args.prune < 1 and 0 <= args.noise <= 1
            and 0 < args.lr <= 0.1):
        raise ValueError("invalid training budget, learning rate, seed, pruning or noise")
    return args


def main(argv=None):
    args = options(argv)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    if not args.resume and args.out.exists() and any(args.out.iterdir()):
        raise ValueError("use a new output directory or --resume")
    if args.resume and not (args.out / "checkpoint.bin").is_file():
        raise ValueError("resume requires a completed epoch and checkpoint.bin in --out")
    raw = read_bounded(args.teacher, 4 << 20)
    teacher = decode(raw)
    projected = project(teacher, args.hidden)
    raw_seed = TRAIN_START + args.seed % 880_000
    batch, layouts, sha = collect(teacher, range(raw_seed, raw_seed + args.train),
                                  args.noise, np.random.default_rng(args.seed))
    held = [GridWorld(i).fingerprint() for i in range(VALID_START, VALID_START+args.eval)]
    if len(set(layouts+held)) != len(layouts+held):
        raise ValueError("duplicate or overlapping layouts")
    config = {k:v for k,v in vars(args).items() if k not in {"out","teacher","epochs","resume"}}
    source_sha = {p.name: digest(p.read_bytes()) for p in sorted(Path(__file__).parent.glob("ascent/*.py"))}
    config.update(teacherSha256=digest(raw), trainStart=raw_seed, validationStart=VALID_START,
                  trainingSha256=sha, validationLayoutsSha256=digest("".join(held).encode()),
                  python=platform.python_version(), torch=str(torch.__version__), numpy=np.__version__,
                  trainerSha256=digest(Path(__file__).read_bytes()), ascentCode=source_sha, batch=BATCH)
    args.out.mkdir(exist_ok=True, parents=True)
    student, losses = fit(args, config, projected, batch)
    pruned = prune(student, args.prune)
    models = {"teacher":raw, "projected":encode(projected,32), "student-fp32":encode(student,32),
              "pruned-fp32":encode(pruned,32), "student":encode(pruned,args.bits)}
    records, trace = assess(models, args)
    teacher_name = args.teacher.name
    if args.teacher.resolve().parent == ROOT/"models":
        teacher_name = "models/" + teacher_name
    replay_args = ["python", "python/train.py", "--teacher", teacher_name, "--out", "runs/replay"]
    for key in ("hidden", "train", "eval", "epochs", "prune", "bits", "noise", "seed", "lr"):
        replay_args.extend(["--"+key, str(getattr(args, key))])
    if args.qat:
        replay_args.append("--qat")
    report = {
        "id": digest(json.dumps([config, args.epochs], sort_keys=True).encode()),
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "status": "preliminary",
        "evaluationBackend": "ASCENT NumPy reference, CPU",
        "ascentRevision": "81e0e51669c0667c80bf7016ff7dccf004269fb9",
        "nativeTargetRevision": json.loads((ROOT/"native/pin.json").read_text())["commit"],
        "reproduce": {"argv": replay_args, "note": "Resolve --teacher by SHA-256 and use a fresh --out folder."},
        "dataset": "ASCENT GridWorld, 13x13 clean teacher trajectories, map bit flips only for student inputs",
        "config": config, "epochs": args.epochs, "losses": losses,
        "protocol": "Paired GridWorld validation seeds, 5 resources in 60 steps. Rows are [collected,steps]. "
                    "Replay resets each episode and uses the indicated control's observations.",
        "limitations": "Single student seed. Validation layouts may have been used by upstream teachers. "
                       "No locked test or deployment claim. Raw logits, no probability calibration.",
        "models": {k: {"bytes":len(v), "sha256":digest(v)} for k,v in models.items()},
        "studentUnderBytes": {str(t):len(models["student"]) < t for t in (1000000,128000,32000,10000,5000,1000)},
        "studentTraceSha256": digest(trace),
        "studentTrace": "student.ptrc, first four clean validation episodes or all if fewer",
        "validationByNoise": records,
    }
    for name, data in models.items():
        if name != "teacher":
            save(args.out/(name+".pico"), data)
    save(args.out/"student.ptrc", trace)
    receipt = (json.dumps(report, indent=2, allow_nan=False)+"\n").encode()
    save(args.out/("report-"+report["id"][:16]+".json"), receipt)
    save(args.out/"report.json", receipt)
    print("Student", len(models["student"]), "bytes")
    for noise, data in records.items():
        print(f"Noise {noise} successes / {args.eval}", {k:v["successes"] for k,v in data.items()})
    return report


if __name__ == "__main__":
    main()
