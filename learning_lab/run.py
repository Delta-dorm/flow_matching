"""Run from the repository root: python -m learning_lab.run --help"""
import argparse
import csv
import hashlib
import json
import os
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import platform
import subprocess
import sys
import time
from pathlib import Path
import torch
from torch.nn import functional as F
from .core import VectorField, linear_path, integrate, sample_target, sliced_wasserstein

DEFAULTS = dict(seed=42, steps=3000, batch_size=512, hidden=128, lr=.001,
                eval_samples=1024, eval_nfes=[10, 20, 40, 80], log_every=100,
                device="cpu", num_threads=2)

def dump_json(path, value):
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, indent=2, ensure_ascii=False), encoding="utf-8")
    temp.replace(path)

def resolve_device(requested):
    if requested == "auto":
        requested = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(requested)
    if device.type not in ("cuda", "cpu"):
        raise ValueError("Only cpu/cuda devices are supported")
    if device.type == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA requested but unavailable. Check the NVIDIA driver and CUDA-enabled PyTorch.")
        torch.empty(1, device=device)  # Also validates the device index.
    return device

def environment(device):
    try:
        commit = subprocess.check_output(["git", "rev-parse", "HEAD"], stderr=subprocess.DEVNULL, text=True).strip()
    except (OSError, subprocess.CalledProcessError):
        commit = None
    source = hashlib.sha256()
    for path in sorted(Path(__file__).parent.glob("*.py")):
        source.update(path.name.encode()); source.update(path.read_bytes())
    return dict(learning_source_sha256=source.hexdigest(), python=sys.version, platform=platform.platform(), torch=str(torch.__version__),
                torch_cuda=torch.version.cuda, device=str(device),
                gpu=torch.cuda.get_device_name(device) if device.type == "cuda" else None,
                git_commit=commit)

def validate(config):
    unknown = set(config) - set(DEFAULTS)
    if unknown:
        raise ValueError("Unknown config keys: " + ", ".join(sorted(unknown)))
    for key in ("steps", "batch_size", "hidden", "eval_samples", "log_every", "num_threads"):
        if type(config[key]) is not int or config[key] <= 0:
            raise ValueError(key + " must be a positive integer")
    if type(config["seed"]) is not int or config["seed"] < 0:
        raise ValueError("seed must be a nonnegative integer")
    if not 0 < config["lr"] < 1:
        raise ValueError("lr must be between 0 and 1")
    if not config["eval_nfes"] or any(type(n) is not int or n <= 0 or n % 2 for n in config["eval_nfes"]):
        raise ValueError("eval_nfes must contain positive even integers (equal Euler/Heun NFE)")

def fixed_batch(config, device, seed):
    g = torch.Generator(device=device).manual_seed(seed)
    n = config["eval_samples"]
    x0 = torch.randn(n, 2, generator=g, device=device)
    x1 = sample_target(n, g, device)
    t = torch.rand(n, 1, generator=g, device=device)
    xt, target = linear_path(x0, x1, t)
    return xt, t, target

def checkpoint(path, model, optimizer, generator, config, step, history):
    value = dict(model=model.state_dict(), optimizer=optimizer.state_dict(),
                 generator=generator.get_state(), torch_rng=torch.get_rng_state(),
                 cuda_rng=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
                 config=config, step=step, history=history)
    tmp = path.with_suffix(".pt.tmp")
    torch.save(value, tmp)
    tmp.replace(path)

def save_history(run_dir, history):
    with (run_dir / "loss.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["step", "train_loss", "heldout_loss"])
        writer.writerows(history)

def evaluate(model, config, device, run_dir, history):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    model.eval()
    g = torch.Generator(device=device).manual_seed(config["seed"] + 10000)
    n = config["eval_samples"]
    noise = torch.randn(n, 2, generator=g, device=device)
    target = sample_target(n, g, device)
    results = dict(metric="empirical sliced W2 (64 fixed projections); lower is better",
                   untrained_noise_distance=sliced_wasserstein(noise, target), samplers=[])
    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    for ax, points, title in [(axes[0], target, "Held-out target"), (axes[1], noise, "Initial noise")]:
        p = points.cpu()
        ax.scatter(p[:, 0], p[:, 1], s=3, alpha=.5)
        ax.set_title(title)
    final_traj = None
    for method in ("euler", "heun"):
        for nfe in config["eval_nfes"]:
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            start = time.perf_counter()
            samples, trajectory = integrate(model, noise, nfe, method)
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            elapsed = time.perf_counter() - start
            results["samplers"].append(dict(method=method, nfe=nfe,
                sliced_w2=sliced_wasserstein(samples, target), seconds=elapsed))
            if method == "heun" and nfe == max(config["eval_nfes"]):
                final_traj = trajectory
                p = samples.cpu()
                axes[2].scatter(p[:, 0], p[:, 1], s=3, alpha=.5)
                axes[2].set_title("Heun, NFE=" + str(nfe))
    for ax in axes:
        ax.set(xlim=(-3.5, 3.5), ylim=(-3.5, 3.5), aspect="equal")
    fig.tight_layout(); fig.savefig(run_dir / "samples.png", dpi=140); plt.close(fig)
    fig, ax = plt.subplots(figsize=(5, 5))
    for index in range(min(64, n)):
        path = final_traj[:, index]
        ax.plot(path[:, 0], path[:, 1], alpha=.35, linewidth=.7)
    ax.set(title="Noise -> data trajectories (Heun)", xlim=(-3.5,3.5), ylim=(-3.5,3.5), aspect="equal")
    fig.tight_layout(); fig.savefig(run_dir / "trajectories.png", dpi=140); plt.close(fig)
    fig, ax = plt.subplots()
    ax.plot([h[0] for h in history], [h[1] for h in history], label="Training batch")
    ax.plot([h[0] for h in history], [h[2] for h in history], label="Fixed held-out")
    ax.set(xlabel="Optimizer step", ylabel="Velocity MSE"); ax.legend()
    fig.tight_layout(); fig.savefig(run_dir / "loss.png", dpi=140); plt.close(fig)
    dump_json(run_dir / "metrics.json", results)
    return results

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="learning_lab/configs/smoke.json")
    parser.add_argument("--run-dir", required=True, type=Path)
    parser.add_argument("--device")
    parser.add_argument("--steps", type=int)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--resume", type=Path, help="Resume ONLY your trusted checkpoint in the same run directory")
    parser.add_argument("--preflight-only", action="store_true")
    args = parser.parse_args()
    config = dict(DEFAULTS)
    config.update(json.loads(Path(args.config).read_text(encoding="utf-8-sig")))
    for key in ("device", "steps", "seed"):
        if getattr(args, key) is not None:
            config[key] = getattr(args, key)
    validate(config)
    device = resolve_device(config["device"])
    torch.set_num_threads(config["num_threads"])
    torch.manual_seed(config["seed"])
    torch.use_deterministic_algorithms(True)
    info = environment(device)
    print(json.dumps(info, ensure_ascii=True), flush=True)
    if args.preflight_only:
        import numpy, matplotlib
        print("Preflight OK; numpy=" + numpy.__version__ + ", matplotlib=" + matplotlib.__version__)
        return
    # Resolve all required plot dependencies BEFORE starting a long training run.
    import numpy, matplotlib
    run_dir = args.run_dir.resolve()
    if args.resume:
        resume = args.resume.resolve()
        if resume.parent != run_dir or not resume.is_file():
            raise ValueError("Resume checkpoint must exist in the same --run-dir")
    elif run_dir.exists() and any(run_dir.iterdir()):
        raise ValueError("Run directory is not empty. Choose a new --run-dir or use --resume.")
    model = VectorField(config["hidden"]).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=config["lr"])
    generator = torch.Generator(device=device).manual_seed(config["seed"] + 1)
    step, history = 0, []
    if args.resume:
        saved = torch.load(args.resume, map_location="cpu", weights_only=True)
        for key in ("seed", "batch_size", "hidden", "lr", "num_threads"):
            if saved["config"][key] != config[key]:
                raise ValueError("Resume config mismatch: " + key)
        previous_device = torch.device(saved["config"]["device"])
        if previous_device.type != device.type:
            raise ValueError("Resume must use the same CPU/CUDA generator type")
        if config["steps"] < saved["step"]:
            raise ValueError("--steps is the total target and cannot precede the checkpoint step")
        model.load_state_dict(saved["model"]); optimizer.load_state_dict(saved["optimizer"])
        generator.set_state(saved["generator"]); torch.set_rng_state(saved["torch_rng"])
        if device.type == "cuda" and saved["cuda_rng"]:
            torch.cuda.set_rng_state_all(saved["cuda_rng"])
        step, history = saved["step"], saved["history"]
    run_dir.mkdir(parents=True, exist_ok=True)
    # Store resolved device, so 'auto' checkpoints have unambiguous resume behavior.
    config["device"] = str(device)
    dump_json(run_dir / "config.json", config)
    dump_json(run_dir / "environment.json", info)
    xt_val, t_val, v_val = fixed_batch(config, device, config["seed"] + 20000)
    model.train()
    for step in range(step + 1, config["steps"] + 1):
        x0 = torch.randn(config["batch_size"], 2, generator=generator, device=device)
        x1 = sample_target(config["batch_size"], generator, device)
        t = torch.rand(config["batch_size"], 1, generator=generator, device=device)
        # EXERCISE 4: replace these lines yourself after understanding the path.
        xt, velocity = linear_path(x0, x1, t)
        optimizer.zero_grad(set_to_none=True)
        loss = F.mse_loss(model(xt, t), velocity)
        if not torch.isfinite(loss):
            raise RuntimeError("Non-finite loss at step " + str(step))
        loss.backward(); optimizer.step()
        if step == 1 or step % config["log_every"] == 0 or step == config["steps"]:
            with torch.no_grad():
                heldout = F.mse_loss(model(xt_val, t_val), v_val).item()
            history.append([step, loss.item(), heldout])
            print("step=%d train=%.5f heldout=%.5f" % (step, loss.item(), heldout), flush=True)
            checkpoint(run_dir / "checkpoint.pt", model, optimizer, generator, config, step, history)
            save_history(run_dir, history)
    # Also supports re-evaluation when checkpoint step == requested total.
    checkpoint(run_dir / "checkpoint.pt", model, optimizer, generator, config, step, history)
    save_history(run_dir, history)
    metrics = evaluate(model, config, device, run_dir, history)
    print(json.dumps(metrics, indent=2), flush=True)

if __name__ == "__main__":
    main()
