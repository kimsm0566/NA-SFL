"""Inventory repository Markdown and local links without traversing result snapshots."""
from pathlib import Path
import argparse,csv,hashlib,json,os,re,collections

ROOT=Path('/workspace/HSFL')
OUT=ROOT/'docs/11-30/02-documentation-cleanup'
SKIP={'.git','.agents','.codex','.aws','__pycache__','node_modules','datasets','results','.cache'}
def files():
    result=[]
    for base,dirs,names in os.walk(ROOT,followlinks=False):
        dirs[:]=[d for d in dirs if d not in SKIP and not Path(base,d).is_symlink()]
        for name in names:
            p=Path(base,name)
            if p.suffix.lower()=='.md':result.append(p)
    return sorted(result)
def kind(rel):
    if rel.startswith('docs/11-30/02-documentation-cleanup/archive/'):return 'archive'
    if rel.startswith('src/reference_external/'):return 'third_party'
    if rel.startswith('.superpowers/'):return 'stale_harness'
    if rel in ['README.md','AGENTS.md','docs/README.md','src/README.md']:return 'entry'
    if rel.startswith('docs/11-30/01-project-memory/'):return 'current_knowledge'
    return 'dated_record' if rel.startswith('docs/') else 'spec_or_reference'
def writecsv(p,rows,columns):
    with p.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=columns);w.writeheader();w.writerows(rows)
def audit(label):
    OUT.mkdir(parents=True,exist_ok=True);inventory=[];links=[]
    for p in files():
        raw=p.read_bytes();text=raw.decode(errors='replace');rel=str(p.relative_to(ROOT));title=next((l.lstrip('# ').strip() for l in text.splitlines() if l.startswith('#')),'Untitled')
        inventory.append(dict(path=rel,kind=kind(rel),lines=len(text.splitlines()),bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest(),title=title))
        clean=re.sub(r'```.*?```','',text,flags=re.S)
        for m in re.finditer(r'!?\[[^\]]*\]\((?:<([^>]+)>|([^\s)]+))(?:\s+[^)]*)?\)',clean):
            target=m.group(1) or m.group(2)
            if re.match(r'^[a-zA-Z][a-zA-Z0-9+.-]*:',target) or target.startswith('#'):continue
            target=target.split('#')[0].split('?')[0]
            if not target:continue
            target=re.sub(r':\d+$','',target)
            if target.startswith('/home/sunmin/HSFL/'):resolved=ROOT/target[len('/home/sunmin/HSFL/'):]
            elif target.startswith('/workspace/HSFL/'):resolved=Path(target)
            else:resolved=p.parent/target
            links.append(dict(source=rel,kind=kind(rel),target=target,exists=resolved.exists()))
    writecsv(OUT/(label+'_markdown_inventory.csv'),inventory,['path','kind','lines','bytes','sha256','title'])
    writecsv(OUT/(label+'_local_links.csv'),links,['source','kind','target','exists'])
    summary=dict(markdown_files=len(inventory),by_kind=dict(collections.Counter(x['kind'] for x in inventory)),markdown_bytes=sum(x['bytes'] for x in inventory),local_links=len(links),broken_links=sum(not x['exists'] for x in links),broken_by_kind=dict(collections.Counter(x['kind'] for x in links if not x['exists'])),excluded=['results/source snapshots (immutable)','datasets','third-party symlink traversal','.git/.agents/.codex/.aws access-controlled metadata'])
    (OUT/(label+'_summary.json')).write_text(json.dumps(summary,indent=2,ensure_ascii=False));print(json.dumps(summary,ensure_ascii=False))
    if label=='after':
        owned=[r for r in links if r['kind'] in ['entry','current_knowledge']]
        assert all(r['exists'] for r in owned),[r for r in owned if not r['exists']]
        cat=ROOT/'docs/11-30/01-project-memory/DOCUMENT_CATALOG.md'
        lines=['# Markdown 전체 목록','', '작성일: 2026-11-30, Asia/Seoul. 결과 snapshot·데이터·권한 제어 메타데이터는 순회하지 않았다. 아래 날짜 문서는 당시 기록이며 현재 실행 지시가 아니다. 제목은 파일에서 추출했다.','']
        for k in ['entry','current_knowledge','dated_record','spec_or_reference','third_party','archive','stale_harness']:
            rows=[r for r in inventory if r['kind']==k]
            if not rows:continue
            lines += ['## '+k,'','| 문서 | 제목 |','|---|---|']
            for r in rows:
                target=os.path.relpath(ROOT/r['path'],cat.parent);lines.append('| ['+r['path']+']('+target+') | '+r['title'].replace('|','/')+' |')
            lines+=['']
        cat.write_text('\n'.join(lines)+'\n')
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('label',choices=['before','after']);audit(a.parse_args().label)
