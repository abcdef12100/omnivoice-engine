"""OmniVoice CPU worker: affinity-aware tuning, load-balanced parts, atomic checkpoints."""
import argparse
import json
import math
import os
from pathlib import Path
import re
import resource
import subprocess
import sys
import time
import zipfile

PROBE_TEXT = [
    "Hôm nay trời đẹp, chúng ta cùng nhau đọc một đoạn văn ngắn để kiểm tra tốc độ tạo giọng nói trên máy tính này.",
    "Mỗi đoạn văn cần được đọc tự nhiên, rõ ràng, đúng dấu câu và giữ nguyên chất lượng của giọng nói đã chọn.",
]

def cpu_count():
    return len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else (os.cpu_count() or 1)

def split_text(text, limit=220):
    chunks, cur = [], ""
    for s in re.split(r"(?<=[.!?…])\s+", text.replace("\n", " ").strip()):
        s = s.strip()
        if not s:
            continue
        if len(cur) + len(s) + bool(cur) <= limit:
            cur = (cur + " " + s).strip()
            continue
        if cur:
            chunks.append(cur)
        while len(s) > limit:
            cut = max(s.rfind(",", 80, limit), s.rfind(" ", 80, limit))
            cut = cut + 1 if cut >= 80 else limit
            chunks.append(s[:cut].strip())
            s = s[cut:].strip()
        cur = s
    if cur:
        chunks.append(cur)
    return chunks

def balanced_assign(parts, n):
    """Largest estimated workload first; bins ordered by stable shard index."""
    bins = [[] for _ in range(n)]
    loads = [0] * n
    for part, chunks in sorted(parts.items(), key=lambda p: (-weight(p[1]), p[0])):
        i = min(range(n), key=lambda x: (loads[x], x))
        bins[i].append(part)
        loads[i] += weight(chunks)
    return bins, loads

def weight(chunks):
    # Each generation has a fixed overhead in addition to the text length.
    return sum(90 + len(c) for c in chunks)

def memory_limit_mib():
    total = next(int(l.split()[1]) // 1024 for l in Path("/proc/meminfo").read_text().splitlines() if l.startswith("MemTotal:"))
    try:
        raw = Path("/sys/fs/cgroup/memory.max").read_text().strip()
        if raw != "max":
            total = min(total, int(raw) // (1024 * 1024))
    except OSError:
        pass
    return total

def init_model(threads, ref):
    for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[key] = str(threads)
    import torch
    from omnivoice import OmniVoice
    torch.set_num_threads(threads)
    torch.set_num_interop_threads(1)
    model = OmniVoice.from_pretrained("k2-fsa/OmniVoice", device_map="cpu", dtype=torch.float32)
    model.eval()
    prompt = model.create_voice_clone_prompt(ref_audio=str(ref))
    return model, prompt

def generate(model, prompt, texts, steps):
    if len(texts) == 1:
        return model.generate(text=texts[0], voice_clone_prompt=prompt, num_step=steps)
    return model.generate(text=texts, voice_clone_prompt=[prompt] * len(texts), num_step=steps)

def peak_mib():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss // 1024

def probe(args):
    model, prompt = init_model(args.threads, args.ref)
    # Warm-up one short item, then compare exactly the same two inputs.
    generate(model, prompt, [PROBE_TEXT[0]], args.steps)
    start = time.monotonic()
    audio = []
    for i in range(0, len(PROBE_TEXT), args.batch):
        audio.extend(generate(model, prompt, PROBE_TEXT[i:i+args.batch], args.steps))
    elapsed = time.monotonic() - start
    if len(audio) != len(PROBE_TEXT):
        raise RuntimeError("Incorrect batch output count")
    if args.probe_output:
        import soundfile as sf
        out = Path(args.probe_output)
        out.mkdir(parents=True, exist_ok=True)
        for i, a in enumerate(audio):
            sf.write(out / f"t{args.threads}_b{args.batch}_{i}.wav", a, 24000)
    print("PROBE_RESULT " + json.dumps({"threads": args.threads, "batch": args.batch,
          "seconds": round(elapsed, 3), "chars_per_second": sum(map(len, PROBE_TEXT)) / elapsed,
          "audio_seconds": sum(len(a) for a in audio)/24000, "peak_mib": peak_mib()}), flush=True)

def tune(args):
    cpus = cpu_count()
    mem = memory_limit_mib()
    candidates = [(cpus, 1)]
    if cpus > 1:
        candidates.append((max(1, cpus//2), 1))
        if mem >= 12000:
            candidates.append((cpus, 2))
    results = []
    for threads, batch in candidates:
        if batch > 1 and not any(r["batch"] == 1 and r["peak_mib"] < mem * .55 for r in results):
            print("Skipping batch=2: insufficient measured RAM headroom", flush=True)
            continue
        cmd = [sys.executable, __file__, "--probe", "--threads", str(threads),
               "--batch", str(batch), "--steps", str(args.steps), "--ref", str(args.ref)]
        if args.probe_output:
            cmd += ["--probe-output", args.probe_output]
        try:
            p = subprocess.run(cmd, capture_output=True, text=True, timeout=420)
            line = next((s for s in p.stdout.splitlines() if s.startswith("PROBE_RESULT ")), None)
            if p.returncode or not line:
                print(f"tune threads={threads} batch={batch} unavailable rc={p.returncode}", flush=True)
                continue
            result = json.loads(line.split(" ", 1)[1])
            print("TUNE_CANDIDATE " + json.dumps(result), flush=True)
            if result["peak_mib"] <= mem * .80:
                results.append(result)
        except subprocess.TimeoutExpired:
            print(f"tune threads={threads} batch={batch} timed out", flush=True)
    if not results:
        raise RuntimeError("No candidate completed within the 80% RAM safety limit")
    baseline = next((r for r in results if r["threads"] == cpus and r["batch"] == 1), None)
    best = max(results, key=lambda r: r["chars_per_second"])
    # Do not switch for tiny, noisy differences.
    if baseline and best["chars_per_second"] < 1.08 * baseline["chars_per_second"]:
        best = baseline
    print("TUNE_SELECTED " + json.dumps(best), flush=True)
    if args.tune_json:
        Path(args.tune_json).write_text(json.dumps({"selected": best, "candidates": results}, indent=2))
    return best["threads"], best["batch"]

def atomic_audio(path, samples):
    import soundfile as sf
    temp = path.with_suffix(".tmp.wav")
    sf.write(temp, samples, 24000)
    temp.replace(path)

def archive_part(part, outdir, count, complete):
    suffix = "chunks" if complete else "partial"
    path = outdir.parent / f"{part}_{suffix}.zip"
    temp = path.with_suffix(".tmp")
    with zipfile.ZipFile(temp, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=1) as z:
        for f in sorted(outdir.glob("[0-9][0-9][0-9][0-9].wav")):
            z.write(f, f.name)
        if not complete:
            z.writestr("checkpoint.json", json.dumps({"part":part,"expected_chunks":count}))
    temp.replace(path)
    if complete:
        (outdir.parent / f"{part}_partial.zip").unlink(missing_ok=True)

def worker(args):
    texts = Path(args.text_dir)
    if args.shard is not None:
        parts = {f"part{i}": split_text((texts / f"part{i}.txt").read_text(encoding="utf-8"))
                 for i in range(args.start, args.end+1)}
        bins, loads = balanced_assign(parts, args.shards)
        selected = bins[args.shard]
        print(f"shard={args.shard} parts={selected} estimated_load={loads[args.shard]} all_loads={loads}", flush=True)
    else:
        selected = args.parts
        parts = {part: split_text((texts / f"{part}.txt").read_text(encoding="utf-8")) for part in selected}
    if not selected:
        return 0
    deadline = time.monotonic() + args.budget_minutes * 60
    threads, batch = (tune(args) if args.auto_tune else (args.threads or cpu_count(), args.batch))
    model, prompt = init_model(threads, args.ref)
    print(f"model loaded threads={threads} batch={batch} steps={args.steps} peak_mib={peak_mib()}", flush=True)
    for part in selected:
        chunks = parts[part]
        outdir = Path("out") / f"chunks_{part}"
        outdir.mkdir(parents=True, exist_ok=True)
        started = time.monotonic()
        # Group similarly sized items, preserving original index in the files.
        pending = sorted((i for i in range(len(chunks)) if not (outdir / f"{i:04d}.wav").exists()),
                         key=lambda i: len(chunks[i]) if batch > 1 else i)
        total_audio = 0
        completed = len(chunks) - len(pending)
        avg_chunk = 0.0
        try:
            while pending:
                group = pending[:batch]
                # Reserve time to zip and upload the partial result.
                if time.monotonic() + max(120, avg_chunk * len(group) * 2) >= deadline:
                    print(f"{part} deadline guard; completed={completed}/{len(chunks)}", flush=True)
                    return 75
                t = time.monotonic()
                audio = generate(model, prompt, [chunks[i] for i in group], args.steps)
                if len(audio) != len(group):
                    raise RuntimeError("Incorrect batch output count")
                for i, a in zip(group, audio):
                    atomic_audio(outdir / f"{i:04d}.wav", a)
                    total_audio += len(a) / 24000
                del pending[:len(group)]
                completed += len(group)
                elapsed = time.monotonic()-t
                avg_chunk = elapsed/len(group)
                print(f"{part} {completed}/{len(chunks)} batch={len(group)} gen={elapsed:.1f}s peak_mib={peak_mib()}", flush=True)
            print(f"{part} DONE chunks={len(chunks)} new_audio_sec={total_audio:.1f} gen_sec={time.monotonic()-started:.1f}", flush=True)
        finally:
            archive_part(part, outdir, len(chunks), completed == len(chunks))
    return 0

def main():
    p = argparse.ArgumentParser()
    p.add_argument("parts", nargs="*")
    p.add_argument("--shard", type=int)
    p.add_argument("--shards", type=int, default=20)
    p.add_argument("--start", type=int, default=474)
    p.add_argument("--end", type=int, default=516)
    p.add_argument("--text-dir", default="data/texts")
    p.add_argument("--ref", default="data/ref.wav")
    p.add_argument("--steps", type=int, default=int(os.environ.get("NUM_STEP","16")))
    p.add_argument("--threads", type=int, default=0)
    p.add_argument("--batch", type=int, default=1)
    p.add_argument("--auto-tune", action="store_true")
    p.add_argument("--tune-only", action="store_true")
    p.add_argument("--probe", action="store_true")
    p.add_argument("--probe-output")
    p.add_argument("--tune-json")
    p.add_argument("--budget-minutes", type=int, default=320)
    args = p.parse_args()
    if args.shard is not None and not 0 <= args.shard < args.shards:
        p.error("invalid shard index")
    if args.steps < 1 or not 1 <= args.batch <= 2 or args.threads < 0 or args.threads > cpu_count():
        p.error("invalid steps/batch/threads")
    if args.probe:
        probe(args)
    elif args.tune_only:
        tune(args)
    else:
        return worker(args)
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
