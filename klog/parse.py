import json
import sys

path = sys.argv[1]
lo, hi = float(sys.argv[2]), float(sys.argv[3])
raw = open(path, encoding='utf-8').read()
rows = []
for chunk in raw.split('\n'):
    chunk = chunk.strip().lstrip(',').strip()
    if not chunk.startswith('{'):
        continue
    try:
        rows.append(json.loads(chunk))
    except json.JSONDecodeError:
        pass
print('entries parsed:', len(rows))
for r in rows:
    if lo <= r['time'] <= hi:
        data = r['data'][:500].replace('\n', ' | ')
        print(f"{r['time']:9.1f} {r['stream_name']:6s} {data}")
