"""Preserve originals, label historical plans, and route dead links to an absence ledger."""
from pathlib import Path
import os,re,json,shutil,hashlib
from documentation_audit_20261130 import ROOT,OUT,files,kind

PAT=re.compile(r'(!?)\[([^\]]*)\]\((?:<([^>]+)>|([^\s)]+))(?:\s+[^)]*)?\)')
ledger=OUT/'MISSING_REFERENCES.md';records=[];changed=[]
def exists(p,target):
    if re.match(r'^[a-zA-Z][a-zA-Z0-9+.-]*:',target) or target.startswith('#'):return True
    target=target.split('#')[0].split('?')[0];target=re.sub(r':\d+$','',target)
    if target.startswith('/home/sunmin/HSFL/'):q=ROOT/target[len('/home/sunmin/HSFL/'):]
    elif target.startswith('/workspace/HSFL/'):q=Path(target)
    else:q=p.parent/target
    return q.exists()
for p in files():
    rel=str(p.relative_to(ROOT))
    if kind(rel)!='dated_record' or rel.startswith('docs/11-30/'):continue
    text=p.read_text();original=text;local=[]
    def sub(m):
        target=m.group(3) or m.group(4)
        if exists(p,target):return m.group(0)
        number=len(records)+1;ident=f'missing-{number:04d}'
        records.append(dict(id=ident,source=rel,label=m.group(2),target=target,image=bool(m.group(1))))
        local.append(ident);to=os.path.relpath(ledger,p.parent)
        return '['+m.group(2)+' — 원본 없음]('+to+'#'+ident+')'
    pieces=re.split(r'(```.*?```)',text,flags=re.S)
    text=''.join(piece if i%2 else PAT.sub(sub,piece) for i,piece in enumerate(pieces))
    plan=p.name.lower()=='plan.md';banner=[]
    if local:banner.append('자료 경로: 일부 원본이 현재 없어 해당 링크에 **원본 없음**을 표시했다. 원래 경로와 정리 전 문서는 [문서 감사]('+os.path.relpath(OUT/'README.md',p.parent)+')에 보존했다.')
    if plan:banner.append('역사적 구현 계획: 이 파일은 작성 당시의 계획이며 현재 실행·위임 지시가 아니다. 현재 범위는 [연구 기억]('+os.path.relpath(ROOT/'docs/11-30/01-project-memory/README.md',p.parent)+')을 확인한다.')
    if banner:
        chunks=text.splitlines();at=next((i+1 for i,l in enumerate(chunks) if l.startswith('#')),0)
        chunks[at:at]=['','> 2026-11-30 문서 정리. '+' '.join(banner),''];text='\n'.join(chunks)+'\n'
    if text==original:continue
    dest=OUT/'archive/historical-documents'/rel;dest.parent.mkdir(parents=True,exist_ok=True);assert not dest.exists();shutil.copy2(p,dest)
    before=hashlib.sha256(p.read_bytes()).hexdigest();p.write_text(text)
    changed.append(dict(path=rel,archive=str(dest.relative_to(ROOT)),before_sha256=before,after_sha256=hashlib.sha256(p.read_bytes()).hexdigest(),dead_links=len(local),plan_label=plan))
lines=['# 정리 시 확인되지 않은 원본 경로','','작성일: 2026-11-30, Asia/Seoul. 실제로 없던 로컬 링크를 명시적으로 안내한다. 삭제된 과거 결과, 없는 문서/코드, 다른 환경의 경로가 포함된다. 부재 확인은 삭제 원인의 확정을 뜻하지 않는다. 데이터나 문서를 추정해서 복원하지 않았다. 원문은 archive/historical-documents에 보존했다.','',f'대상 링크: {len(records)}개.']
for r in records:
    lines += ['', '### '+r['id'],'', '- 문서: `'+r['source']+'`','- 원래 표제: '+r['label'],'- 원래 경로: `'+r['target']+'`']
ledger.write_text('\n'.join(lines)+'\n')
(OUT/'historical_document_changes.json').write_text(json.dumps(changed,indent=2,ensure_ascii=False))
print(json.dumps(dict(changed_documents=len(changed),replaced_dead_links=len(records),plans_labeled=sum(r['plan_label'] for r in changed)),ensure_ascii=False))
