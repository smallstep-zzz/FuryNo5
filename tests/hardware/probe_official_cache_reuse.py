"""Use the installed official FXB engine/cache through fxbX's native passthrough."""
import argparse,json,os,time
from pathlib import Path

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--model',required=True);p.add_argument('--fxb',required=True);p.add_argument('--out',type=Path,required=True)
    a=p.parse_args();a.out.mkdir(parents=True,exist_ok=False)
    trace=a.out/'trace.json'
    os.environ.update(HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',RUST_LOG='span=info',TUC_PROFILE_LEVEL='info',FURIOSA_TELEMETRY_TARGET='telemetry_core,telemetry_sprinter',FURIOSA_PROFILER_OUTPUT_PATH=str(trace))
    from fxbx import hug
    from fxbex.settings import npu_lock
    from furiosa_llm import LLM,SamplingParams
    from furiosa_llm.metadata.config_types import SchedulerConfig,PrefixCacheConfig
    result={'scope':'official registered FXB engine/cache compatibility; not custom model support','model':a.model,'fxb':a.fxb,'requests':[]}
    llm=None;start=time.monotonic()
    try:
        with npu_lock():
            try:
                llm=hug(LLM)(a.model,fxb=a.fxb,fxbex=False,devices='npu:2',max_model_len=512,
                    scheduler_config=SchedulerConfig(profile_guided_decode_batching=False,prefix_cache_config=PrefixCacheConfig(enabled=True),max_concurrency=1))
                result['load_s']=time.monotonic()-start
                for _ in range(2):
                    begin=time.time_ns();tick=time.monotonic()
                    output=llm.generate('Reply with a short greeting.',SamplingParams(max_tokens=2,min_tokens=2,ignore_eos=True,temperature=0))
                    result['requests'].append({'begin_ns':begin,'end_ns':time.time_ns(),'seconds':time.monotonic()-tick,'output':str(output)[:1200]})
                metrics=getattr(llm.engine,'get_prometheus_metrics',None)
                if callable(metrics):
                    raw=str(metrics());(a.out/'metrics.txt').write_text(raw)
                    result['cache_metrics']=[line for line in raw.splitlines() if 'cache' in line.split('{',1)[0].lower() and not line.startswith('#')][:25]
            finally:
                if llm is not None:llm.shutdown();llm=None
        from probe_native_bucket_selection import trace_summary
        result['trace']=trace_summary(trace,(result['requests'][0]['begin_ns'],result['requests'][-1]['end_ns']))
        result['status']='passed' if result['trace'].get('request_npu',{}).get('tasks',0)>0 else 'trace_unknown'
        result['cpu_model_operator_audit']='not_collected; tokenization and sampling are normal host work'
    except BaseException as error:
        result.update(status='failed',error=type(error).__name__+': '+str(error)[:1600]);raise
    finally:
        if llm is not None:llm.shutdown()
        result['total_s']=time.monotonic()-start
        (a.out/'result.json').write_text(json.dumps(result,indent=2));print(json.dumps({k:v for k,v in result.items() if k not in ('trace','requests')}),flush=True)

if __name__=='__main__':main()
