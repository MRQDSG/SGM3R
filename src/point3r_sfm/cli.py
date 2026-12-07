import argparse,json,os
from pathlib import Path

def main():
    p=argparse.ArgumentParser(description='SGM3R streaming reconstruction and evaluation.')
    sub=p.add_subparsers(dest='command',required=True)
    a=sub.add_parser('prepare');a.add_argument('--config',required=True)
    a=sub.add_parser('predict');a.add_argument('--run',required=True)
    a=sub.add_parser('evaluate');a.add_argument('--run',required=True);a.add_argument('--budget',type=int,choices=[300,400,500]);a.add_argument('--native-diagnostics',action='store_true')
    a=sub.add_parser('run');a.add_argument('--config',required=True)
    args=p.parse_args()
    from .runtime import bootstrap
    bootstrap()
    if args.command=='prepare':
        from .prepare import prepare
        prepare(args.config)
    elif args.command=='predict':
        from .runner import predict
        predict(args.run)
    elif args.command=='evaluate':
        from .evaluate import evaluate
        evaluate(args.run,args.budget,native_diagnostics=args.native_diagnostics)
    else:
        from .prepare import prepare
        from .runner import predict
        from .evaluate import evaluate
        out=prepare(args.config);predict(out);evaluate(out)
if __name__=='__main__':main()
