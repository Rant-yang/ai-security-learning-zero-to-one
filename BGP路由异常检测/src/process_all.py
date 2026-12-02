#!/usr/bin/env python3
import sys
from pathlib import Path
import pandas as pd
sys.path.append(str(Path.home()/'bgp-anomaly'/'routing-anomaly-detection'))
from data.routeviews.fetch_updates import load_updates_to_df
from routing_monitor.monitor import Monitor

REPO=Path.home()/'bgp-anomaly'/'routing-anomaly-detection'
d=REPO/'data'/'routeviews'/'updates'/'wide'
files=sorted(p for p in d.iterdir() if p.is_file() and not p.name.endswith('.bz2'))
print(f'files: {len(files)}', flush=True)
out=REPO/'routing_monitor'/'detection_result'/'wide'/'route_change'
out.mkdir(parents=True, exist_ok=True)
mon=Monitor(); total=0
for i,fp in enumerate(files,1):
    _, date, tm = fp.name.split('.')
    df=load_updates_to_df(fp).sort_values(by='timestamp')
    mon.consume(df, detect=True)
    rc=pd.DataFrame.from_records(mon.route_changes); mon.route_changes=[]
    rc.to_csv(out/f'{date}.{tm}.csv', index=False)
    total+=len(rc)
    if i%24==0: print(f'[{i}/{len(files)}] changes={total}', flush=True)
print(f'done, changes={total}', flush=True)
