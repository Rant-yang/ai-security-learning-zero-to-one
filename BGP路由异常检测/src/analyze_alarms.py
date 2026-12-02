#!/usr/bin/env python3
from pathlib import Path
import pandas as pd
import ast

D = Path.home()/'bgp-anomaly'/'routing-anomaly-detection'/'routing_monitor'/'detection_result'/'wide'/'reported_alarms'/'202408'
files = sorted(D.glob('*.alarms.csv'))
df = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
print(f'报警文件: {len(files)}')
print(f'报警记录: {len(df)}')
print(f'涉及不同前缀: {df["prefix2"].nunique()}')
print(f'涉及不同 vantage point: {df["vantage_point"].nunique()}')
print(f'时间范围: {pd.to_datetime(df["timestamp"].min(), unit="s")} ~ {pd.to_datetime(df["timestamp"].max(), unit="s")}')
print()
ev = df.groupby(['prefix2','path1','path2']).agg(
    records=('forwarder','size'), vps=('vantage_point','nunique'), diff=('diff','mean')).reset_index()
ev = ev.sort_values('vps', ascending=False)
print('=== 按观测到它的 vantage point 数排序，前 8 个事件 ===')
for _,r in ev.head(8).iterrows():
    print(f'{r.prefix2:20s} vps={r.vps:3d} rec={r.records:4d} diff={r["diff"]:.1f}')
    print(f'    {r.path1}')
    print(f' -> {r.path2}')
ev.to_csv(Path.home()/'bgp-anomaly'/'alarm_events.csv', index=False)
print(f'\n事件数: {len(ev)}，已保存 alarm_events.csv')
