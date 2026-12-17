import time,json
from pathlib import Path
import torch
from .evaluate import load_checkpoint

def benchmark(checkpoint,device):
    if device.type!='cuda': raise RuntimeError('GPU required for comparable memory and latency')
    model,cfg=load_checkpoint(checkpoint,device); x=torch.randn(1,3,cfg['size'],cfg['size'],device=device); params=sum(p.numel() for p in model.parameters() if p.requires_grad)
    # Reconstruction head is unused during inference; count it separately.
    inference_params=params-sum(p.numel() for p in getattr(model,'recon',torch.nn.Identity()).parameters())
    from fvcore.nn import FlopCountAnalysis
    with torch.inference_mode():
        analysis=FlopCountAnalysis(model,x); flops=analysis.total(); unsupported=dict(analysis.unsupported_ops())
    with torch.inference_mode(),torch.autocast('cuda',dtype=torch.float16,enabled=cfg['amp']):
        for _ in range(50): model(x)
        torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats(); start=time.perf_counter()
        for _ in range(200): model(x)
        torch.cuda.synchronize(); ms=(time.perf_counter()-start)*1000/200; mem=torch.cuda.max_memory_allocated()/1e9
    history_path=Path(checkpoint).parent/'history.json'
    history=json.loads(history_path.read_text()) if history_path.exists() else []
    epochs=[r for r in history if r['phase']=='supervised']
    peaks=[r['peak_training_memory_GB'] for r in epochs if r.get('peak_training_memory_GB') is not None]
    return dict(training_seconds_per_epoch=sum(r['seconds'] for r in epochs)/len(epochs) if epochs else None,peak_training_memory_GB=max(peaks) if peaks else None,parameters_M=inference_params/1e6,all_trainable_parameters_M=params/1e6,flops_G=flops/1e9,flop_convention='fvcore counts one fused multiply-add as one; unsupported operators not counted',unsupported_ops=unsupported,inference_ms=ms,fps=1000/ms,peak_inference_allocated_GB=mem,gpu=torch.cuda.get_device_name(device),torch=torch.__version__,cuda=torch.version.cuda,cudnn=torch.backends.cudnn.version())
