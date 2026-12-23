"""Train ASL-SSDA for cross-domain suspension bridge damage identification."""
import argparse
import os
from pathlib import Path
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
os.environ.setdefault('PYTHONUTF8','1')
from asl_ssda.training import run

def parser():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-root", type=Path, required=True, help="Directory containing input images")
    p.add_argument("--splits", type=Path, required=True, help="Directory containing split manifests")
    p.add_argument("--weights", type=Path, help="Optional local backbone state dict")
    p.add_argument("--preload", action="store_true", help="Cache resized input images in RAM")
    p.add_argument('--seed',type=int,default=0)
    p.add_argument('--steps',type=int,default=500)
    p.add_argument('--output',type=Path,default=Path('runs')/'seed0')
    p.add_argument('--device',default='cpu')
    p.add_argument('--net',choices=['resnet34','alexnet'],default='resnet34')
    p.add_argument('--precision',choices=['fp32','bf16'],default='fp32')
    p.add_argument('--threads',type=int,default=2)
    p.add_argument('--batch-size',type=int,default=24)
    p.add_argument('--lr',type=float,default=.01)
    p.add_argument('--multi',type=float,default=.1)
    p.add_argument('--temperature',type=float,default=.05)
    p.add_argument('--entropy-weight',type=float,default=.1)
    p.add_argument('--mmd-weight',type=float,default=.1)
    p.add_argument('--threshold',type=float,default=.95)
    p.add_argument('--pseudo-temperature',type=float,default=1.)
    p.add_argument('--eval-every',type=int,default=50)
    p.add_argument('--log-every',type=int,default=50)
    p.add_argument('--audit-only',action='store_true')
    return p

if __name__=='__main__':
    args=parser().parse_args()
    if min(args.steps,args.batch_size,args.eval_every,args.log_every,args.threads)<1:raise ValueError('Positive settings required')
    if min(args.lr, args.multi, args.temperature, args.pseudo_temperature, args.entropy_weight) <= 0:
        raise ValueError("Learning rates, temperatures and entropy weight must be positive")
    if not 0 <= args.threshold <= 1 or args.mmd_weight < 0:
        raise ValueError("Threshold must be in [0, 1] and MMD weight must be nonnegative")
    run(args)
