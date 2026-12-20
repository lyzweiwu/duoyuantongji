from pathlib import Path
from collections import Counter
from itertools import combinations
import json
import csv
import hashlib

# Recompute the submitted results from the final 210-question coding table.
import argparse

work = Path(__file__).resolve().parent
root = work.parent
parser = argparse.ArgumentParser(description='复算十年上海秋考试题统计')
parser.add_argument('--source-root', type=Path, default=root.parent,
                    help='原卷所在仓库根目录，或直接包含十套原卷的目录')
args = parser.parse_args()
manifest = json.loads((work / 'source_manifest.json').read_text(encoding='utf-8'))
source = {int(f['name'][:4]): f for f in manifest}
years = list(range(2017, 2027))
table = root / 'outputs' / '2017—2026上海秋考数学210题统计编码_2026-12-18.csv'
with table.open(encoding='utf-8-sig', newline='') as f:
    records = {}
    for r in csv.DictReader(f):
        y, q = int(r['年份']), int(r['题号'])
        assert (y, q) not in records and r['题面来源'] == source[y]['url']
        records[y, q] = [r['主要考点'], r['具体任务（摘要）']]
assert set(records) == {(y, q) for y in years for q in range(1, 22)}

# Verify each source file using the original Git blob SHA.
for f in manifest:
    p = args.source_root / f['file']
    if not p.is_file():
        p = args.source_root / f['name']
    data = p.read_bytes()
    assert len(data) == f['size'], f['name']
    assert hashlib.sha1(f'blob {len(data)}\0'.encode()+data).hexdigest() == f['sha'], f['name']
categories = {y:[records[y,q][0] for q in range(1,22)] for y in years}
groups = [(0,6),(6,12),(12,14),(14,16)]

def distribution(ys):
    all_small = [categories[y][:16] for y in ys]
    cats = Counter(c for row in all_small for c in row)
    return [[c, *[sum(row[i:j].count(c) for row in all_small) for i,j in groups],
             count, sum(c in row for row in all_small)] for c,count in cats.most_common()]

def match(a,b):
    return sum(x==y for x,y in zip(a,b))

def unordered_match(a,b):
    return sum((Counter(a)&Counter(b)).values())

def mode(rows):
    cols = zip(*rows)
    return [max(reversed(col), key=col.count) for col in cols]

def recent_weighted(rows, decay=.75):
    out = []
    for col in zip(*rows):
        scores = Counter()
        for i,c in enumerate(reversed(col)):
            scores[c] += decay**i
        out.append(max(reversed(col),key=lambda c:scores[c]))
    return out

small_back, big_back = [], []
for i,y in enumerate(years[1:],1):
    prev, actual = categories[y-1][:16],categories[y][:16]
    small_back.append([y,match(prev,actual),sum(unordered_match(prev[a:b],actual[a:b]) for a,b in groups),unordered_match(prev,actual)])
    history=[categories[z][16:] for z in years[:i]]
    a,b=history[-1], categories[y][16:]
    big_back.append([y,match(mode(history),b),match(a,b),match(recent_weighted(history),b),unordered_match(a[:3],b[:3])+match(a[3:],b[3:])])
profiles = [categories[y][16:] for y in years]
dist = [[round(1-match(a,b)/5,2) for b in profiles] for a in profiles]
def jaccard(a,b):
    a,b=set(a),set(b)
    return len(a&b)/len(a|b)
jac = [jaccard(a[:3],b[:3]) for a,b in combinations(profiles,2)]
def mean(v):return sum(v)/len(v)
small = distribution(years)
recent=distribution(years[-4:])
big_cross = [[c,*[sum(p[j]==c for p in profiles) for j in range(5)]] for c in sorted(set(x for row in profiles for x in row))]

# Average-linkage agglomeration on the normalized Hamming distance.
clusters=[(i,) for i in range(10)]
merges=[]
while len(clusters)>1:
    v,a,b=min((mean([dist[i][j] for i in a for j in b]),a,b) for a,b in combinations(clusters,2))
    merges.append([list(a),list(b),round(v,4)])
    clusters.remove(a);clusters.remove(b);clusters.append(tuple(sorted(a+b)))

assert sum(r[-2] for r in small)==160
assert [sum(r[i] for r in small) for i in range(1,5)] == [60,60,20,20]
assert sum(sum(r[1:]) for r in big_cross)==50
data = {
    'years':years,'source':source,'categories':categories,'small':small,'recent':recent,
    'small_back':small_back,'big_back':big_back,'profiles':profiles,'distance':dist,
    'big_cross':big_cross,'jaccard_mean':mean(jac),'jaccard_recent':mean([jaccard(a[:3],b[:3]) for a,b in combinations(profiles[-4:],2)]),
    'merges':merges,'big_mode':mode(profiles),'big_recent':profiles[-1],'big_weighted':recent_weighted(profiles),
    'records':{y:[records[y,q] for q in range(1,22)] for y in years},
}
(work/'statistics.json').write_text(json.dumps(data,ensure_ascii=False,indent=2))
print(json.dumps({k:data[k] for k in ['small','recent','small_back','big_back','profiles','big_cross','jaccard_mean','jaccard_recent','merges','big_mode','big_recent','big_weighted']},ensure_ascii=False,indent=2))
