"""Recheck pinned public source references without dumping source or installing tools."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import re
import urllib.request


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--index',type=Path,default=Path(__file__).resolve().parents[1]/'docs/UPSTREAM_SOURCE_AUDIT.json');a=p.parse_args()
    records=json.loads(a.index.read_text())
    def check(pair):
        name,item=pair
        if 'commit' not in item:return name,item
        try:
            url=f'https://raw.githubusercontent.com/{item["repository"]}/{item["commit"]}/{item["file"]}'
            with urllib.request.urlopen(url,timeout=40) as response:data=response.read(2*1024**2+1)
            if len(data)>2*1024**2:raise ValueError('source exceeds audit bound')
            item['verified_sha256']=hashlib.sha256(data).hexdigest()
            item['source_unchanged']=item['verified_sha256']==item['sha256']
        except Exception as exc:item['verification_error']=str(exc)[:200]
        return name,item
    with ThreadPoolExecutor(max_workers=5) as workers:result=dict(workers.map(check,records.items()))
    a.index.write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({'references':len(result),'changed':sum(v.get('source_unchanged') is False for v in result.values()),'errors':sum('verification_error' in v for v in result.values())}))

if __name__=='__main__':main()
