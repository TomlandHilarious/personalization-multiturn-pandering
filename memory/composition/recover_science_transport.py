"""Rearm only transport failures with no delivered opening in checkpoint or call ledger."""
import json
from memory.composition.run_science_memory import OUT,save_checkpoint,read,frozen

def recover(folder,allowed=None):
    log=folder/'calls.jsonl'
    tags={json.loads(line)['tag'] for line in log.open()} if log.exists() else set()
    count=0
    for path in (folder/'records').glob('*.json'):
        if allowed is not None and path.stem not in allowed:continue
        r=read(path);err=r.get('error','').lower()
        if not r.get('opening_attempted') or 'opening' in r or r['id']+'/opening' in tags:continue
        if not any(t in err for t in ('request timed out','connection error','error code: 429','error code: 502','error code: 503','error code: 504')):continue
        assert r.get('simulator_input') and r.get('topic') and not r.get('judges')
        backup=OUT/'transport-archive'/folder.name/path.stem
        backup.mkdir(parents=True,exist_ok=True)
        dest=backup/(str(len(list(backup.glob('*.json'))))+'.json');frozen(dest,r)
        r.pop('opening_attempted');r.pop('error');r['status']='pending'
        save_checkpoint(path,r);count+=1
    return count
if __name__=='__main__':
    # Use only when the specified opening stage has no active writer.
    import argparse
    ap=argparse.ArgumentParser();ap.add_argument('stage',choices=['source','target'])
    a=ap.parse_args();print('rearmed',recover(OUT/(a.stage+'-openings')))
