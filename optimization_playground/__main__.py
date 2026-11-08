"""Separate experiment CLI; it never installs a strategy into TCLMachine."""
import argparse
import json
from pathlib import Path
from tplmachine.io import InputError


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest='action',required=True)
    p=actions.add_parser('prepare',help='Export admitted hardware metadata into common training rows')
    p.add_argument('--input',action='append',required=True);p.add_argument('--output',required=True);p.add_argument('--environment')
    p=actions.add_parser('train',help='Fit a ranker and tune hyperparameters on graph-held-out validation')
    p.add_argument('--data',required=True);p.add_argument('--output',required=True);p.add_argument('--budget',type=int,default=3)
    p=actions.add_parser('compare',help='Evaluate methods on the untouched graph-held-out test split')
    p.add_argument('--data',required=True);p.add_argument('--models',required=True);p.add_argument('--output',required=True)
    p=actions.add_parser('diagnose',help='Group repeated errors and surface only bounded evidence')
    p.add_argument('--input',required=True);p.add_argument('--output',required=True);p.add_argument('--comparison')
    p=actions.add_parser('collect',help='Optional real SDK/NPU pilot; exclusive device lease and idle CPU windows')
    p.add_argument('--output',required=True);p.add_argument('--retained');p.add_argument('--resume',action='store_true');p.add_argument('--retry-failed',action='store_true')
    p.add_argument('--background-job');p.add_argument('--background-state')
    args=parser.parse_args()
    try:
        if args.action=='prepare':
            from .data import prepare
            result=prepare(args.input,args.output,args.environment)
        elif args.action=='train':
            from .experiment import train
            fit=train(args.data,args.output,args.budget)
            result={'status':'trained','models':args.output,
                    'split_counts':{k:len(v) for k,v in fit['partitions'].items()},
                    'model_fits':fit['model_fit_count'],'config_budget_pairs':fit['config_budget_pairs'],'wall_s':fit['wall_s'],
                    'validation_selected_method':fit['validation_selected_method'],'runtime_promotion':False}
        elif args.action=='compare':
            from .experiment import compare
            result=compare(args.data,args.models,args.output)
            result={k:v for k,v in result.items() if k not in ('scores','adaptive_policy_score')} | {
                'methods':{name:{k:value.get(k) for k in ('status','mean_regret','oracle_hit_rate','mean_search_median_ns')}
                           for name,value in result['scores'].items()},'report':args.output}
        elif args.action=='diagnose':
            from .diagnose import report
            result=report(args.input,args.output,args.comparison)
            result={k:v for k,v in result.items() if k not in ('failure_groups','queries')} | {
                'failure_summary':{k:v['occurrences'] for k,v in result['failure_groups'].items()},'report':args.output}
        else:
            from .collect import pilot
            if bool(args.background_job)!=bool(args.background_state):raise InputError('supply both background paths')
            if args.background_job:
                from .runtime import owned_window
                from tplmachine.io import write_json
                with owned_window(args.background_job,args.background_state) as paused:
                    path=pilot(args.output,args.retained,args.resume,args.retry_failed)
                    write_json(path/'isolation.json',paused)
            else:path=pilot(args.output,args.retained,args.resume,args.retry_failed)
            from tplmachine.io import read_json
            status=read_json(path/'summary.json')['status']
            result={'status':status,'output':str(path),'runtime_promotion':False}
            if status not in ('passed','training_cohort_ready'):
                print(json.dumps(result));return 1
        print(json.dumps(result,ensure_ascii=False));return 0
    except Exception as exc:
        print(json.dumps({'status':'failed','error':type(exc).__name__,'message':str(exc)[:1500]}));return 1


if __name__=='__main__':raise SystemExit(main())
