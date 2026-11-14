"""Build/load a tiny native FXB without model-specific lowering or runtime compile."""
import argparse
import json
import time
import torch


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('action',choices=('build','run'));p.add_argument('package')
    a=p.parse_args();torch.manual_seed(42)
    model=torch.nn.Sequential(torch.nn.Linear(8,12),torch.nn.ReLU(),torch.nn.Linear(12,8)).bfloat16().eval().requires_grad_(False)
    x=torch.randn(4,8,dtype=torch.bfloat16)
    if a.action=='build':
        from tplmachine.fxb_export.model_export import build_model
        report=build_model(model,a.package,example_inputs=(x,),concurrency=4)['result']
        print(json.dumps({k:report[k] for k in ('status','output','regions','unique_kernels','reused_kernels','timings_s')}))
    else:
        from fxbx import GraphFXB
        expected=model(x);started=time.perf_counter()
        with GraphFXB(a.package,weights=model.state_dict()) as runtime:
            load=time.perf_counter()-started;started=time.perf_counter();actual,=runtime.predict((x,));seconds=time.perf_counter()-started
            torch.testing.assert_close(actual,expected,atol=.02,rtol=.02)
        print(json.dumps({'status':'numerical_check_passed','load_s':load,'request_s':seconds,
                          'shape':list(actual.shape),'dtype':str(actual.dtype),
                          'note':'Use official profiling for NPU acceptance; numerical equality alone is insufficient.'}))


if __name__=='__main__':main()
