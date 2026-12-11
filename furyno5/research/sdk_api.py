"""Bounded discovery of named public TCL operations, never execution evidence."""
import argparse
import importlib.metadata
import inspect
import json
from pathlib import Path
import re


def describe(names, operation):
    names=list(names)
    if not 1<=len(names)<=64 or any(not isinstance(n,str) or not re.fullmatch('[A-Za-z][A-Za-z0-9_]*',n) for n in names):
        raise ValueError('request1..64 public operation names')
    names=list(dict.fromkeys(names))
    rows=[]
    for name in names:
        value=getattr(operation,name,None)
        row={'name':name,'available':callable(value),'compiled':False,'npu_verified':False}
        if row['available']:
            try:row['signature']=str(inspect.signature(value))[:512]
            except (ValueError,TypeError):row['signature']='unavailable'
            row['doc_summary']=(inspect.getdoc(value) or '').split('\n\n',1)[0][:400]
        rows.append(row)
    return {'schema':'tclmachine.public-sdk-api.v1','operations':rows,
            'policy':'named public API metadata only; presence is not supported dtype, compilation or NPU proof'}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('names',nargs='+');parser.add_argument('--out',type=Path)
    args=parser.parse_args()
    from furiosa.tcl import operation
    result=describe(args.names,operation)
    result['sdk']={name:importlib.metadata.version(name) for name in ('furiosa-torch','furiosa-tcc')}
    raw=json.dumps(result,ensure_ascii=False,indent=2)
    if args.out:
        args.out.parent.mkdir(parents=True,exist_ok=True)
        args.out.write_text(raw+'\n')
    print(raw)


if __name__=='__main__':main()
