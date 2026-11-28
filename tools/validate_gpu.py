#!/usr/bin/env python3
"""Small GPU correctness checks; never a paper accuracy measurement or full training."""
import argparse
import gc
import hashlib
import json
from pathlib import Path
import platform
import subprocess
import sys
import tempfile
import time
import traceback


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--cifar-root', type=Path, help='Optional existing CIFAR-10 root; never downloaded')
    args = parser.parse_args()
    root = args.root.resolve()
    if args.output.exists():
        raise FileExistsError(args.output)
    sys.path.insert(0, str(root))
    import torch
    from torch.nn import functional as F
    from torchvision import datasets, transforms
    from lowgradq.checkpoints import load_model_state, read_checkpoint
    from lowgradq.layers import QuantizedConv2d
    from lowgradq.models import MODEL_BUILDERS, build_model
    from lowgradq.quantization import QuantizationConfig, find_optim_threshold, grad_quantization, symmetric_quantization
    from lowgradq.train import config_path, load_config, main as train_main

    if not torch.cuda.is_available():
        raise RuntimeError('CUDA is unavailable; install a CUDA-enabled PyTorch build and check device access')
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    report = dict(kind='gpu_functional_validation_not_accuracy', timestamp_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
                  python=platform.python_version(),
                  torch=str(torch.__version__), cuda_build=torch.version.cuda,
                  gpu_names=[torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())],
                  full_training=False,
                  paper_accuracy_remeasurement=False, rlsru_validated=False, checks=[],
                  skipped_checks=[])
    report['nvidia_smi'] = subprocess.check_output(['nvidia-smi', '--query-gpu=index,name,driver_version,memory.total,memory.used', '--format=csv'], text=True)
    report['source_sha256'] = {str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest()
                               for base in ('lowgradq', 'cifar10', 'imagenet') for p in sorted((root/base).rglob('*'))
                               if p.is_file() and p.suffix in ('.py', '.json')}

    def check(name, callback):
        start = time.monotonic()
        try:
            details = callback()
            entry = dict(name=name, passed=True, details=details)
        except Exception:
            entry = dict(name=name, passed=False, traceback=traceback.format_exc())
        entry['seconds'] = round(time.monotonic() - start, 3)
        report['checks'].append(entry)
        print(json.dumps(entry), flush=True)
        gc.collect()
        for i in range(torch.cuda.device_count()):
            with torch.cuda.device(i):
                torch.cuda.empty_cache()

    def quantizer_checks():
        tested = 0
        for device_index in range(torch.cuda.device_count()):
            device = torch.device('cuda', device_index)
            # Exact CPU/GPU agreement with fixed random numbers and representable grids.
            x = torch.tensor([-4., -2., -1., -0.5, 0., 0.5, 1., 2., 4.], dtype=torch.float64)
            random = torch.tensor([0.0, 0.125, 0.25, 0.375, 0.5, 0.625, 0.75, 0.875, 0.99], dtype=torch.float64)
            for bits in (4, 6, 8):
                expected = grad_quantization(x, bits, 1., 4., random)
                actual = grad_quantization(x.to(device), bits, 1., 4., random.to(device))
                torch.testing.assert_close(actual.cpu(), expected, rtol=0, atol=0)
                for subset in ('positive', 'absolute', 'all'):
                    cfg = QuantizationConfig(bits=bits, ots_subset=subset)
                    for edge in (torch.zeros(9), torch.ones(9), -torch.ones(9), torch.tensor([1.]), torch.empty(0)):
                        edge = edge.to(device)
                        th, maximum = find_optim_threshold(edge, cfg)
                        restored = grad_quantization(edge, bits, th, maximum)
                        torch.testing.assert_close(restored, edge, rtol=0, atol=0)
                        tested += 1
            with torch.no_grad():
                assert torch.equal(symmetric_quantization(torch.zeros(9, device=device)), torch.zeros(9, device=device))
        return dict(devices=torch.cuda.device_count(), bits=[4, 6, 8], ots_subsets=['positive', 'absolute', 'all'], boundary_cases=tested, fixed_random_cpu_gpu_exact=True)

    def convolution_reference():
        comparisons = []
        for groups in (1, 4):
            torch.manual_seed(7)
            layer = QuantizedConv2d(4, 4, 3, stride=2, padding=2, dilation=2, groups=groups, bias=True).double().cuda(0)
            x = torch.randn(2, 4, 9, 9, dtype=torch.float64, device='cuda:0', requires_grad=True)
            output = layer(x)
            upstream = torch.randn_like(output)
            torch.cuda.manual_seed_all(91)
            threshold, maximum = find_optim_threshold(upstream, layer.quantization)
            quant_grad = grad_quantization(upstream, 8, threshold, maximum)
            qx = symmetric_quantization(x).cpu().requires_grad_()
            qw = symmetric_quantization(layer.weight).cpu().requires_grad_()
            bias = layer.bias.detach().cpu().requires_grad_()
            reference = F.conv2d(qx, qw, bias, stride=2, padding=2, dilation=2, groups=groups)
            reference.backward(quant_grad.cpu())
            torch.cuda.manual_seed_all(91)
            output.backward(upstream)
            torch.testing.assert_close(output.cpu(), reference, rtol=1e-10, atol=1e-10)
            torch.testing.assert_close(x.grad.cpu(), qx.grad, rtol=1e-10, atol=1e-10)
            torch.testing.assert_close(layer.weight.grad.cpu(), qw.grad, rtol=1e-10, atol=1e-10)
            # Original code intentionally accumulates bias from the unquantized gradient.
            torch.testing.assert_close(layer.bias.grad.cpu(), upstream.cpu().sum((0, 2, 3)), rtol=1e-10, atol=1e-10)
            comparisons.append(dict(groups=groups, stride=2, dilation=2, dtype='float64', passed=True))
        return comparisons

    def model_step(name, device_index):
        config = load_config(config_path(name))
        torch.manual_seed(20261129)
        device = torch.device('cuda', device_index)
        model = build_model(name, QuantizationConfig(**config['quantization'])).to(device)
        model.train()
        size, classes = (32, 10) if name.startswith('cifar10') else (224, 1000)
        x = torch.randn(2, 3, size, size, device=device)
        y = torch.tensor([0, 1], device=device)
        weight = next(model.parameters())
        before = weight.detach().clone()
        optimizer = torch.optim.SGD(model.parameters(), lr=config['lr'], momentum=config['momentum'], weight_decay=config['weight_decay'])
        output = model(x)
        assert output.shape == (2, classes) and torch.isfinite(output).all()
        loss = F.cross_entropy(output, y)
        loss.backward()
        parameters = list(model.parameters())
        assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in parameters)
        assert any(torch.count_nonzero(p.grad).item() for p in parameters)
        optimizer.step()
        assert all(torch.isfinite(p).all() for p in parameters)
        assert not torch.equal(before, weight)
        model.eval()
        with torch.no_grad():
            assert torch.isfinite(model(x)).all()
        torch.cuda.synchronize(device)
        return dict(model=name, device=str(device), input_shape=list(x.shape), output_shape=list(output.shape),
                    synthetic=True, finite_loss_gradients_parameters=True, optimizer_updated_weight=True,
                    quantization=config['quantization'])

    def actual_cifar_step():
        config = load_config(config_path('cifar10_resnet20'))
        transform = transforms.Compose([transforms.ToTensor(), transforms.Normalize(**config['normalization'])])
        data = datasets.CIFAR10(args.cifar_root, train=True, download=False, transform=transform)
        images = torch.stack([data[i][0] for i in range(2)]).cuda(0)
        labels = torch.tensor([data[i][1] for i in range(2)], device='cuda:0')
        model = build_model(config['model'], QuantizationConfig(**config['quantization'])).cuda(0)
        optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
        loss = F.cross_entropy(model(images), labels)
        loss.backward()
        assert torch.isfinite(loss) and all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
        optimizer.step()
        return dict(dataset='CIFAR10 train', diagnostic_samples=2, device='cuda:0', backward_and_step=True, accuracy_measured=False)

    def runner_resume():
        with tempfile.TemporaryDirectory(prefix='lowgradq_gpu_cli_') as tmp:
            base = ['--config', str(config_path('cifar10_resnet20')), '--device', 'cuda:0', '--smoke', '--workers', '0', '--threads', '2']
            first, second = Path(tmp)/'first', Path(tmp)/'resumed'
            train_main(base+['--output', str(first)])
            state1 = read_checkpoint(first/'last.pt')
            assert state1['epoch']==1 and state1['cuda_rng'] is not None and state1['optimizer']['state']
            resumed = train_main(base+['--resume',str(first/'last.pt'),'--output',str(second)])
            state2 = read_checkpoint(second/'last.pt')
            assert resumed['epoch']==2 and state2['scheduler']['last_epoch']==2
            assert state2['smoke'] and state2['optimizer']['state']
            evaluated = train_main(base+['--weights',str(second/'last.pt'),'--evaluate'])
            assert evaluated['smoke'] and evaluated['evaluation']['samples']==2
        return dict(model='cifar10_resnet20', device='cuda:0', save_resume_evaluate=True,
                    optimizer_scheduler_cuda_rng_saved=True, synthetic=True, temporary_checkpoints_removed=True)

    check('quantizer_cuda_boundaries_and_cpu_reference', quantizer_checks)
    check('convolution_cuda_vs_cpu_autograd_reference', convolution_reference)
    for i, name in enumerate(MODEL_BUILDERS):
        check('model_step_'+name, lambda name=name, i=i: model_step(name, i % torch.cuda.device_count()))
    if args.cifar_root is not None:
        check('actual_cifar_backward_step', actual_cifar_step)
    else:
        report['skipped_checks'].append(dict(name='actual_cifar_backward_step', reason='No --cifar-root supplied'))
    check('runner_cuda_save_resume_evaluate', runner_resume)
    report['passed'] = all(c['passed'] for c in report['checks'])
    report['passed_checks'] = sum(c['passed'] for c in report['checks'])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2)+'\n')
    print(json.dumps(dict(passed=report['passed'], passed_checks=report['passed_checks'], total_checks=len(report['checks']), skipped_checks=len(report['skipped_checks']), report=str(args.output))), flush=True)
    return 0 if report['passed'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
