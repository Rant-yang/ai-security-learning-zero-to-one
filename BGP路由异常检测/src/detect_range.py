#!/usr/bin/env python3
import sys, time, subprocess
from datetime import datetime
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor

import click
import pandas as pd

REPO = Path.home() / 'bgp-anomaly' / 'routing-anomaly-detection'
sys.path.append(str(REPO))

from data.routeviews.fetch_updates import get_all_collectors, get_archive_list, load_updates_to_df
from routing_monitor.monitor import Monitor

MIRRORS = ['http://archive.routeviews.org', 'http://routeviews.org']


def fetch(url, collector, retries=4):
    '''带重试和镜像回退的下载，已存在则跳过。'''
    fname = url.split('/')[-1]
    out = REPO / 'data' / 'routeviews' / 'updates' / collector / fname
    fpath = out.with_suffix('')
    if fpath.exists():
        return fpath
    out.parent.mkdir(parents=True, exist_ok=True)

    path_part = url.split('/', 3)[3]          # route-views.wide/bgpdata/...
    candidates = [m + '/' + path_part for m in MIRRORS]

    for attempt in range(retries):
        for cand in candidates:
            r = subprocess.run(['curl', '-sS', '--max-time', '90', '-o', str(out), cand])
            if r.returncode == 0 and out.exists() and out.stat().st_size > 0:
                subprocess.run(['bzip2', '-f', '-d', str(out)], check=True)
                return fpath
        time.sleep(3 * (attempt + 1))
    raise RuntimeError(f'download failed: {url}')


@click.command()
@click.option('--collector', default='wide')
@click.option('--dtime1', required=True)
@click.option('--dtime2', required=True)
@click.option('--workers', default=8)
def main(collector, dtime1, dtime2, workers):
    d1 = datetime.strptime(dtime1, '%Y%m%d%H%M')
    d2 = datetime.strptime(dtime2, '%Y%m%d%H%M')
    out = REPO / 'routing_monitor' / 'detection_result' / collector / 'route_change'
    out.mkdir(parents=True, exist_ok=True)

    urls = get_archive_list(collector, get_all_collectors(), d1, d2)
    print(f'archives: {len(urls)}', flush=True)

    with ThreadPoolExecutor(max_workers=workers) as ex:
        files = list(ex.map(lambda u: fetch(u, collector), urls))
    print(f'downloaded: {len(files)}', flush=True)

    mon = Monitor()
    total = 0
    for i, fp in enumerate(files, 1):
        _, date, tm = fp.name.split('.')
        df = load_updates_to_df(fp).sort_values(by='timestamp')
        mon.consume(df, detect=True)
        rc = pd.DataFrame.from_records(mon.route_changes)
        mon.route_changes = []
        rc.to_csv(out / f'{date}.{tm}.csv', index=False)
        total += len(rc)
        if i % 24 == 0:
            print(f'[{i}/{len(files)}] route_changes={total}', flush=True)
    print(f'done, route_changes={total}', flush=True)


if __name__ == '__main__':
    main()
