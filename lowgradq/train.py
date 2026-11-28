"""One explicit runner for CIFAR-10 and ImageNet; import has no training side effects."""

import argparse
from dataclasses import asdict
import json
from pathlib import Path
import random

import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from .checkpoints import load_model_state, read_checkpoint, save_checkpoint
from .models import MODEL_BUILDERS, build_model
from .quantization import QuantizationConfig


def config_path(model_name):
    """Locate the canonical configuration in its dataset directory."""
    if model_name not in MODEL_BUILDERS:
        raise ValueError(f"Unsupported model: {model_name}")
    dataset, architecture = model_name.split("_", 1)
    return Path(__file__).resolve().parents[1] / dataset / "configs" / f"{architecture}.json"


def parser(dataset=None):
    if dataset not in (None, "cifar10", "imagenet"):
        raise ValueError(f"Unsupported dataset: {dataset}")
    p = argparse.ArgumentParser(description=__doc__ if dataset is None else f"LowGradQ {dataset} training and evaluation")
    if dataset is not None:
        choices = [name.split("_", 1)[1] for name in MODEL_BUILDERS if name.startswith(dataset + "_")]
        p.add_argument("--model", choices=choices, help="Model within this dataset (default: first model)")
    p.add_argument("--config", type=Path, required=dataset is None,
                   help="Optional custom config for a dataset entry point; required for the shared runner")
    data_default = Path(__file__).resolve().parents[1] / "cifar10/data" if dataset == "cifar10" else None
    p.add_argument("--data-root", type=Path, default=data_default)
    p.add_argument("--output", type=Path)
    p.add_argument("--device", default="cpu", help="cpu or cuda:N")
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--epochs", type=int)
    p.add_argument("--batch-size", type=int)
    p.add_argument("--mode", choices=("dagq", "fp32"), default="dagq")
    p.add_argument("--ots-subset", choices=("positive", "absolute", "all"))
    p.add_argument("--bits", type=int, help="Gradient bits; W/A stay at 8 bits")
    group = p.add_mutually_exclusive_group()
    group.add_argument("--weights", type=Path, help="Initialize/evaluate from a local checkpoint")
    group.add_argument("--resume", type=Path, help="Resume an epoch-boundary checkpoint from this runner")
    p.add_argument("--evaluate", action="store_true")
    p.add_argument("--smoke", action="store_true", help="One synthetic train/eval batch; not an accuracy measurement")
    return p


def load_config(path):
    config = json.loads(path.read_text())
    if config["model"] not in MODEL_BUILDERS:
        raise ValueError("Unsupported model")
    if config["dataset"] not in ("cifar10", "imagenet"):
        raise ValueError("Unsupported dataset")
    if not config["model"].startswith(config["dataset"] + "_"):
        raise ValueError("Model and dataset disagree")
    QuantizationConfig(**config["quantization"])
    return config


def loaders(config, args, device):
    if args.smoke:
        # Exercise all layers at normal input resolution, using a small batch.
        size = 32 if config["dataset"] == "cifar10" else 224
        classes = 10 if config["dataset"] == "cifar10" else 1000
        count = args.batch_size or 2
        generator = torch.Generator().manual_seed(args.seed)
        data = TensorDataset(torch.randn(count, 3, size, size, generator=generator),
                             torch.randint(classes, (count,), generator=generator))
        loader = DataLoader(data, batch_size=count, shuffle=False, num_workers=0)
        return loader, loader
    if args.data_root is None:
        raise ValueError("--data-root is required outside --smoke")
    from torchvision import datasets, transforms
    normalize = transforms.Normalize(config["normalization"]["mean"], config["normalization"]["std"])
    if config["dataset"] == "cifar10":
        training = transforms.Compose([transforms.RandomHorizontalFlip(), transforms.RandomCrop(32, 4),
                                       transforms.ToTensor(), normalize])
        validation = transforms.Compose([transforms.ToTensor(), normalize])
        train_data = None if args.evaluate else datasets.CIFAR10(args.data_root, train=True, transform=training, download=False)
        val_data = datasets.CIFAR10(args.data_root, train=False, transform=validation, download=False)
    else:
        training = transforms.Compose([transforms.Resize(256), transforms.RandomCrop(224),
                                       transforms.RandomHorizontalFlip(), transforms.ToTensor(), normalize])
        validation = transforms.Compose([transforms.Resize(256), transforms.CenterCrop(224), transforms.ToTensor(), normalize])
        train_data = None if args.evaluate else datasets.ImageFolder(args.data_root / "train", training)
        val_data = datasets.ImageFolder(args.data_root / "val", validation)
        if len(val_data.classes) != 1000:
            raise ValueError("ImageNet validation must contain 1000 class directories")
        if train_data is not None and train_data.class_to_idx != val_data.class_to_idx:
            raise ValueError("ImageNet train/val class mappings differ")
    kwargs = dict(batch_size=config["batch_size"], num_workers=args.workers, pin_memory=device.type == "cuda")
    return (DataLoader(train_data, shuffle=True, **kwargs) if train_data is not None else None,
            DataLoader(val_data, shuffle=False, **kwargs))


def run_epoch(model, loader, device, optimizer=None):
    model.train(optimizer is not None)
    total = correct = 0
    loss_sum = 0.0
    with torch.set_grad_enabled(optimizer is not None):
        for images, targets in loader:
            images, targets = images.to(device), targets.to(device)
            if optimizer is not None:
                optimizer.zero_grad(set_to_none=True)
            logits = model(images)
            loss = nn.functional.cross_entropy(logits, targets)
            if not bool(torch.isfinite(loss)):
                raise FloatingPointError("Non-finite loss")
            if optimizer is not None:
                loss.backward()
                if not all(bool(torch.isfinite(p.grad).all()) for p in model.parameters() if p.grad is not None):
                    raise FloatingPointError("Non-finite parameter gradient")
                optimizer.step()
            count = targets.numel()
            total += count
            correct += (logits.argmax(1) == targets).sum().item()
            loss_sum += loss.item() * count
    if total == 0:
        raise ValueError("Empty dataset")
    return dict(loss=loss_sum / total, top1=100.0 * correct / total, samples=total)


def main(argv=None, dataset=None):
    args = parser(dataset).parse_args(argv)
    if dataset is not None and args.config is None:
        default_model = "resnet20" if dataset == "cifar10" else "resnet18"
        args.config = config_path(f"{dataset}_{args.model or default_model}")
    config = load_config(args.config)
    if dataset is not None:
        if config["dataset"] != dataset:
            raise ValueError(f"The {dataset} entry point cannot run a {config['dataset']} configuration")
        if args.model is not None and config["model"] != f"{dataset}_{args.model}":
            raise ValueError("--model and --config select different models")
    if args.threads < 1 or args.workers < 0:
        raise ValueError("Require threads >= 1 and workers >= 0")
    torch.set_num_threads(args.threads)
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable; use --device cpu for a smoke check")
    for name in ("epochs", "batch_size"):
        value = getattr(args, name)
        if value is not None:
            config[name] = value
        if config[name] < 1:
            raise ValueError(f"{name} must be positive")
    if args.ots_subset:
        config["quantization"]["ots_subset"] = args.ots_subset
    if args.bits is not None:
        config["quantization"]["bits"] = args.bits
    config["quantization"]["enabled"] = args.mode == "dagq"
    quantization = QuantizationConfig(**config["quantization"])
    config["quantization"] = asdict(quantization)
    if args.evaluate and not (args.weights or args.resume or args.smoke):
        raise ValueError("Evaluation requires --weights/--resume, or explicit --smoke")
    if not args.evaluate and not args.smoke and args.output is None:
        raise ValueError("Training requires a new --output directory")
    if args.output is not None and args.output.exists() and any(args.output.iterdir()):
        raise FileExistsError("Use a new empty --output directory; existing results are never overwritten")
    model = build_model(config["model"], quantization).to(device)
    payload = read_checkpoint(args.weights or args.resume) if args.weights or args.resume else None
    if payload is not None:
        load_model_state(model, payload, config["model"])
    train_loader, val_loader = loaders(config, args, device)
    runtime = dict(config=config, seed=args.seed, smoke=args.smoke, device=str(device),
                   data_root=str(args.data_root) if args.data_root else None,
                   torch=str(torch.__version__), cuda=torch.version.cuda,
                   weights=str(args.weights) if args.weights else None,
                   resume=str(args.resume) if args.resume else None)
    if args.output is not None:
        args.output.mkdir(parents=True, exist_ok=True)
        (args.output / "run.json").write_text(json.dumps(runtime, indent=2) + "\n")
    if args.evaluate:
        result = dict(evaluation=run_epoch(model, val_loader, device), smoke=args.smoke)
        print(json.dumps(result))
        if args.output:
            (args.output / "evaluation.json").write_text(json.dumps(result, indent=2) + "\n")
        return result
    optimizer = torch.optim.SGD(model.parameters(), lr=config["lr"], momentum=config["momentum"],
                                weight_decay=config["weight_decay"])
    if config["scheduler"] == "multistep":
        scheduler = torch.optim.lr_scheduler.MultiStepLR(optimizer, milestones=config["milestones"], gamma=0.1)
    elif config["scheduler"] == "cosine":
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=config["epochs"])
    else:
        raise ValueError("Unknown scheduler")
    start, best = 0, float("-inf")
    if args.resume:
        required = {"optimizer", "scheduler", "epoch", "best_top1", "rng", "config", "smoke"}
        if not required <= payload.keys():
            raise ValueError("Legacy checkpoints lack training state; use --weights for initialization")
        # Descriptive metadata can change independently of the training recipe.
        saved_config = {k: v for k, v in payload["config"].items() if k != "provenance_note"}
        training_config = {k: v for k, v in config.items() if k != "provenance_note"}
        if saved_config != training_config or payload["smoke"] != args.smoke:
            raise ValueError("Resume configuration differs from saved run")
        optimizer.load_state_dict(payload["optimizer"])
        scheduler.load_state_dict(payload["scheduler"])
        start, best = payload["epoch"], payload["best_top1"]
        torch.set_rng_state(payload["rng"])
        if device.type == "cuda" and payload.get("cuda_rng") is not None:
            torch.cuda.set_rng_state_all(payload["cuda_rng"])
        random.setstate(payload["python_rng"])
    stop = start + 1 if args.smoke else config["epochs"]
    if start >= stop:
        raise ValueError("Checkpoint already completed the configured epochs")
    for epoch in range(start, stop):
        train = run_epoch(model, train_loader, device, optimizer)
        validation = run_epoch(model, val_loader, device)
        scheduler.step()
        improved = validation["top1"] > best
        best = max(best, validation["top1"])
        result = dict(epoch=epoch + 1, train=train, validation=validation, best_top1=best, smoke=args.smoke)
        print(json.dumps(result), flush=True)
        if args.output is not None:
            with (args.output / "metrics.jsonl").open("a") as stream:
                stream.write(json.dumps(result) + "\n")
            state = dict(epoch=epoch + 1, state_dict=model.state_dict(), optimizer=optimizer.state_dict(),
                         scheduler=scheduler.state_dict(), best_top1=best, config=config, smoke=args.smoke,
                         rng=torch.get_rng_state(), python_rng=random.getstate(),
                         cuda_rng=torch.cuda.get_rng_state_all() if device.type == "cuda" else None)
            save_checkpoint(args.output / "last.pt", state)
            if improved:
                save_checkpoint(args.output / "best.pt", state)
    return result


def cli():
    """Console entry point must return None rather than a metrics dictionary."""
    main()


if __name__ == "__main__":
    cli()
