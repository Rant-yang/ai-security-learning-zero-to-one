#!/usr/bin/env python3
import sys, time, subprocess
from datetime import datetime
from pathlib import Path
sys.path.append(str(Path.home()/'bgp-anomaly'/'routing-anomaly-detection'))
from data.routeviews.fetch_updates import get_all_collectors, get_archive_list

REPO = Path.home()/'bgp-anomaly'/'routing-anomaly-detection'
COLLECTOR='wide'
MIRRORS=['http://archive.routeviews.org','http://routeviews.org']

urls = get_archive_list(COLLECTOR, get_all_collectors(),
                        datetime.strptime(sys.argv[1],'%Y%m%d%H%M'),
                        datetime.strptime(sys.argv[2],'%Y%m%d%H%M'))
d = REPO/'data'/'routeviews'/'updates'/COLLECTOR
d.mkdir(parents=True, exist_ok=True)

def missing():
    out=[]
    for u in urls:
        f=d/u.split('/')[-1]
        if not f.with_suffix('').exists(): out.append(u)
    return out

for rnd in range(30):
    todo=missing()
    if not todo:
        print(f'all {len(urls)} files present'); break
    print(f'round {rnd}: {len(todo)} missing', flush=True)
    for u in todo:
        f=d/u.split('/')[-1]; part=f.with_suffix('.part')
        for cand in (MIRRORS[0]+'/'+u.split('/',3)[3], MIRRORS[1]+'/'+u.split('/',3)[3]):
            r=subprocess.run(['curl','-sS','--max-time','90','-o',str(part),cand])
            if r.returncode==0 and part.exists() and part.stat().st_size>0:
                subprocess.run(['bzip2','-f','-d','-c',str(part)],stdout=open(f.with_suffix(''),'wb'),check=True)
                part.unlink()
                break
        else:
            part.unlink(missing_ok=True)
    time.sleep(5)
else:
    print('still missing:', len(missing()))
