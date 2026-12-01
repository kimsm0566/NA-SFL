"""Keep CSV column order stable across optional controller branches."""
import csv
from pathlib import Path

def append(path,rows):
    if not rows:return
    path=Path(path);new=not path.exists()
    if new:fields=list(rows[0])
    else:
        with path.open(newline='') as f:fields=next(csv.reader(f))
    if any(set(r)!=set(fields) for r in rows):raise ValueError('CSV schema changed: '+str(path))
    with path.open('a',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=fields)
        if new:writer.writeheader()
        writer.writerows(rows)
