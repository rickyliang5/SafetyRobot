"""Benchmark the SAFER portal over loopback with a disposable SQLite database."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import csv
import json
import logging
import math
from pathlib import Path
import platform
import sqlite3
from statistics import mean
import sys
from threading import Barrier, Thread
from time import perf_counter

import requests
from werkzeug.serving import make_server

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'Portal'))
from test_portal import ADMIN_PASSWORD, API_KEY, Harness, make_jpeg, meta, post


def percentile95(samples):
    return sorted(samples)[math.ceil(.95 * len(samples)) - 1] if samples else None


def stats(name, records):
    samples = [record['ms'] for record in records]
    return dict(endpoint=name, requests=len(records),
                failures=sum(not record['ok'] for record in records),
                mean_ms=round(mean(samples),2),
                p95_ms=round(percentile95(samples),2),
                statuses=dict(Counter(str(record['status']) for record in records)))


def measure(concurrency, jpeg):
    with Harness(with_auth=True) as harness:
        for _ in range(50):
            response=post(harness.client, image=jpeg)
            if response.status_code != 201:
                raise RuntimeError(f'Seed failed: {response.status_code}')
        harness.app.config['TESTING']=False
        server=make_server('127.0.0.1', 0, harness.app, threaded=True)
        thread=Thread(target=server.serve_forever, daemon=True)
        thread.start()
        url=f'http://127.0.0.1:{server.server_port}'
        sessions=[]
        try:
            for _ in range(concurrency):
                session=requests.Session()
                session.trust_env=False
                sessions.append(session)
                response=session.post(url+'/login',data={'password':ADMIN_PASSWORD},
                                      timeout=10,allow_redirects=False)
                if response.status_code != 302 or not session.cookies:
                    raise RuntimeError('Authentication failed during setup')
            barrier=Barrier(concurrency+1)

            def worker(index, session):
                rows=[]
                barrier.wait(timeout=10)
                for i in range(index, 200, concurrency):
                    route, expected = (('/',200) if i%10<5 else
                                       ('/stats',200) if i%10<8 else
                                       ('/api/v1/violations',201))
                    start=perf_counter()
                    status='request_error'
                    try:
                        if expected==201:
                            response=session.post(url+route, headers={'X-API-Key':API_KEY},
                                                  data={'metadata':json.dumps(meta())},
                                                  files={'image':('snapshot.jpg',jpeg,'image/jpeg')},timeout=10)
                        else:
                            response=session.get(url+route,timeout=10,allow_redirects=False)
                        status=response.status_code
                    except requests.RequestException:
                        pass
                    rows.append(dict(endpoint=route,status=status,ok=status==expected,
                                     ms=(perf_counter()-start)*1000))
                return rows

            with ThreadPoolExecutor(max_workers=concurrency) as pool:
                jobs=[pool.submit(worker,i,s) for i,s in enumerate(sessions)]
                start=perf_counter()
                barrier.wait(timeout=10)
                records=[row for job in jobs for row in job.result()]
                duration=perf_counter()-start
            with sqlite3.connect(harness.appmod.DB_PATH) as db:
                stored=db.execute('SELECT COUNT(*) FROM violations').fetchone()[0]-50
            successful_uploads=sum(r['endpoint']=='/api/v1/violations' and r['ok'] for r in records)
            return dict(clients=concurrency,requests_per_second=round(len(records)/duration,2),
                        uploaded_rows=stored, successful_uploads=successful_uploads,
                        endpoints=[stats('all',records)]+[
                            stats(path,[r for r in records if r['endpoint']==path])
                            for path in ('/','/stats','/api/v1/violations')])
        finally:
            for session in sessions:
                session.close()
            server.shutdown()
            server.server_close()
            thread.join()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,required=True)
    args=parser.parse_args()
    logging.getLogger('werkzeug').setLevel(logging.ERROR)
    jpeg=make_jpeg()
    tiers=[]
    for clients in (1,5,10,20):
        result=measure(clients,jpeg)
        tiers.append(result)
        print(json.dumps(result),flush=True)
    args.out.mkdir(parents=True,exist_ok=True)
    (args.out/'summary.json').write_text(json.dumps(
        dict(platform=platform.platform(),processor=platform.processor(),jpeg_bytes=len(jpeg),
             server='Threaded Werkzeug over localhost',seeded_events_per_tier=50,tiers=tiers),
        indent=2),encoding='utf-8')
    records=[dict(clients=t['clients'],requests_per_second=t['requests_per_second'],
                  uploaded_rows=t['uploaded_rows'],successful_uploads=t['successful_uploads'],**e)
             for t in tiers for e in t['endpoints']]
    with (args.out/'results.csv').open('w',newline='',encoding='utf-8') as stream:
        writer=csv.DictWriter(stream,fieldnames=records[0])
        writer.writeheader()
        writer.writerows(records)


if __name__=='__main__':
    main()
