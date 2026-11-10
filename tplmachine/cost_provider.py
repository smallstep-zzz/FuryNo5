"""Official estimated cycles first, explicitly tagged learned fallback second."""
import math
import os
from pathlib import Path

from .io import digest,file_digest,read_json
from .official_tools import capabilities


class CostEstimator:
    def __init__(self,data_root=None,*,target='renegade-8pe',prior_registry=None,tool=None,evaluator=None,predict_log=None):
        self.root=Path(data_root or Path.home()/'.cache/TCLMachine/improvement').resolve()
        self.target=target;self.tool=tool if tool is not None else capabilities()
        self.registry=Path(prior_registry or os.environ.get('TCLMACHINE_PRIOR_REGISTRY',Path.home()/'.local/share/tclmachine/compiler-priors'))
        self.evaluator=evaluator;self.predict_log=predict_log

    def evaluate(self,source,*,shape=None,operator='aten.mm.default',dtype='bfloat16'):
        from .improvement import Workspace,cached_evaluation
        source=Path(source)
        work=Workspace(self.root)
        try:
            key=digest({'tcl_sha256':file_digest(source),'tool':self.tool,'target':self.target})
            if self.tool.get('available') and self.tool.get('evaluate_tcl'):
                row,new=cached_evaluation(self.root,key,source,self.tool,self.target,self.evaluator)
            else:row,new={'status':'failed','message':'official estimator unavailable'},False
            return dict(self.from_observation(row,shape=shape,operator=operator,dtype=dtype),cached=not new)
        finally:work.close()

    def from_observation(self,row,*,shape=None,operator='aten.mm.default',dtype='bfloat16'):
        result={'estimated_cycles':None,'unit':'cycles','value_origin':'unknown','policy':'official_first_then_learned_fallback',
                'hardware_measured':False,'hardware_calibration_used':False,'selector_label_eligible':False}
        value=row.get('estimated_cycles')
        if (row.get('status')=='estimated' and row.get('source_kind')=='compiler_estimate'
                and type(value) in (int,float) and math.isfinite(value) and value>0):
            return dict(result,estimated_cycles=value,value_origin='official_estimator',learned_predictor_used=False)
        result['official_failure']=row.get('message','official value not available')
        try:
            if operator!='aten.mm.default' or dtype!='bfloat16' or not shape or len(shape)!=3 or any(type(v) is not int or v<1 for v in shape):
                raise ValueError('learned fallback needs its supported BF16 mm M,K,N contract')
            prior=read_json(self.registry/'latest.json');meta=prior['metadata']
            if (not prior.get('improvement_only') or prior.get('runtime_eligible') is not False
                    or meta.get('target')!='compiler_estimated_cycles'
                    or meta.get('status')!='proposal_better_than_constant'
                    or meta.get('scope_sha256')!=digest({'tool':self.tool,'target':self.target})):
                raise ValueError('no compatible validated compiler-cost prior')
            if file_digest(prior['model'])!=meta['model_sha256']:raise ValueError('prior model hash mismatch')
            features=[math.log2(v) for v in shape]
            if self.predict_log is None:
                import xgboost as xgb
                import numpy as np
                model=xgb.XGBRegressor();model.load_model(prior['model'])
                predicted=float(model.predict(np.asarray([features]))[0])
            else:predicted=float(self.predict_log(features,prior))
            value=math.exp(predicted)
            if not math.isfinite(value) or value<=0:raise ValueError('nonfinite learned estimate')
            return dict(result,estimated_cycles=value,value_origin='learned_surrogate',learned_predictor_used=True,
                model_version=prior['version'],validation_mean_abs_log_error=meta.get('validation_mean_abs_log_error'),
                uncertainty='validation error is not a confidence bound; unseen contracts may extrapolate',
                runtime_acceptance=False)
        except Exception as exc:
            return dict(result,learned_predictor_used=False,fallback_unavailable=str(exc)[:500])


    def recommend(self, candidates, *, shape=None, operator='aten.mm.default', dtype='bfloat16'):
        """Rank alternative TCL sources; this cannot activate an execution plan.

        Caller must supply semantically equivalent candidates. Cost units stay
        cycles, not invented wall time. Missing estimates are deferred, not zero.
        """
        if not candidates or len(candidates)>32 or len({c['id'] for c in candidates})!=len(candidates):
            raise ValueError('recommend requires 1..32 uniquely named candidates')
        rows=[]
        for candidate in candidates:
            try:
                result=self.evaluate(candidate['source'],shape=shape,operator=operator,dtype=dtype)
            except Exception as exc:
                result={'estimated_cycles':None,'value_origin':'unknown','error':str(exc)[:400]}
            rows.append({'id':candidate['id'],**result})
        rows.sort(key=lambda r:(r.get('estimated_cycles') is None,r.get('estimated_cycles') or float('inf'),r['id']))
        known=[r for r in rows if r.get('estimated_cycles') is not None]
        return {'recommended_candidate':known[0]['id'] if known else None,'candidates':rows,
                'runtime_activation':False,'actual_speedup':'not_measured',
                'required_gates':['same_semantics','exact_ABI','CPU_numerical_reference','NPU_trace'],
                'policy':'official estimate first; scoped learned fallback; unknown costs deferred'}
