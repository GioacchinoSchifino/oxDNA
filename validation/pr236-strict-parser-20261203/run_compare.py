#!/usr/bin/env python3
"""Isolated comparison of exact function bodies, not an engine build."""
from pathlib import Path
import subprocess, tempfile, shutil, concurrent.futures, json, random, struct, hashlib, csv
D=Path(__file__).resolve().parent
PARSER_SHA='a3c4fa864b262d5f3c0d580e2c74f66fd5e3bad0'
b=(D/'fast_double_parser.h').read_bytes(); assert hashlib.sha1(f'blob {len(b)}\0'.encode()+b).hexdigest()==PARSER_SHA
examples=[('N',s) for s in ['0','-0','1','-1','+1','.5','-.5','1.','001','1e2','1e-2','0.1','-0.1','1e309','-1e309','1e39','-1e39','1.7976931348623157e308','1.7976931348623159e308','3.4028234663852886e38','3.402823466385289e38','-3.402823466385289e38','1e-9999','5e-324','-5e-324','1abc','1.2.3','1e','1e+','nan','NaN','inf','-Inf','0x1p0','1\x00junk','1 ',' 1','', '+','.', '1e309e','1,25']]+[('C',s) for s in ['1','-1','1.00000001','-1.00000001','0.12345678901234567','-0.9876543210987654','1.0000000000000002','-1.0000000000000002','1e309']]
rng=random.Random(236); cases=list(examples)
for i in range(2500):
 sign=rng.choice(['','-','+']); digits=''.join(str(rng.randrange(10)) for _ in range(rng.randrange(1,35)))
 k=rng.randrange(len(digits)+1); mant=digits if i%4==0 else digits[:k]+'.'+digits[k:]; exp=rng.choice(['','e'+str(rng.randint(-400,400)),'E+'+str(rng.randint(0,400)),'e-'+str(rng.randint(0,400))]); token=sign+mant+exp
 cases.append(('N',token))
 if i%5==0:cases.append(('N',token+rng.choice(['xyz','e','..1','\x00x',' ','\t'])))
for i in range(500):cases.append(('C',f'{rng.uniform(-1.00001,1.00001):.17g}'))
cases=list(dict.fromkeys(cases)); data=''.join(ctx+'\t'+s.encode().hex()+'\n' for ctx,s in cases)
compilers=[x for x in ('g++','clang++') if shutil.which(x)]
configs=[(c,st,p,fast) for c in compilers for st in ('c++14','c++17') for p in ('double','float') for fast in (False,True)]
roundings=['nearest','down','up','zero']
def expected(ctx,s,p):
 if s in ['1e309','-1e309','1.7976931348623159e308','1abc','1.2.3','1e','1e+','nan','NaN','inf','-Inf','0x1p0','1\x00junk','1 ',' 1','','+','.','1e309e','1,25']:return 'REJECT'
 if ctx=='C' and s in ['1.00000001','-1.00000001','1.0000000000000002','-1.0000000000000002']:return 'REJECT'
 if p=='float' and s in ['1e39','-1e39','1.7976931348623157e308','3.402823466385289e38','-3.402823466385289e38']:return 'REJECT'
 known={'0':0.,'-0':-0.,'1':1.,'-1':-1.,'+1':1.,'.5':.5,'-.5':-.5,'1.':1.,'001':1.,'1e2':100.,'1e-2':.01,'0.1':.1,'-0.1':-.1,'1e-9999':0.,'0.12345678901234567':0.12345678901234567,'-0.9876543210987654':-0.9876543210987654,'3.4028234663852886e38':float.fromhex('0x1.fffffep127')}
 if s in known:return 'OK:'+struct.pack('>d',known[s]).hex()
 return None

def run(cfg):
 c,st,p,fast=cfg; label=f'{c}_{st}_{p}_{"fast" if fast else "ordinary"}'
 with tempfile.TemporaryDirectory() as td:
  exe=Path(td)/'probe'; cmd=[c,'-std='+st,'-O3']+(['-DPROBE_FLOAT'] if p=='float' else [])+(['-ffast-math'] if fast else [])+[str(D/'compare.cpp'),'-o',str(exe)]
  subprocess.run(cmd,capture_output=True,text=True,check=True)
  details=[]; stats=[]
  for rounding in roundings:
   proc=subprocess.run([str(exe),rounding,'C'],input=data,capture_output=True,text=True,check=True)
   rows=[line.split('\t') for line in proc.stdout.splitlines()]; assert len(rows)==len(cases),(label,len(rows),len(cases)); assert all(len(r)==3 for r in rows)
   differences=[]; upstream_rejects_valid=0; upstream_accepts_invalid=0; upstream_value_changes=0; nonfinite=0; indep=[]; nindep=0
   for (ctx,s),(base,up,cand) in zip(cases,rows):
    if base!=cand:differences.append({'context':ctx,'token':s,'baseline':base,'candidate':cand})
    if up.startswith('NONFINITE'):nonfinite+=1
    if base.startswith('OK') and up=='REJECT':upstream_rejects_valid+=1
    if base=='REJECT' and up!='REJECT':upstream_accepts_invalid+=1
    if base.startswith('OK') and up.startswith('OK') and base!=up:upstream_value_changes+=1
    if rounding=='nearest' and (ctx,s) in examples:
     e=expected(ctx,s,p)
     if e is not None:
      nindep+=1
      if cand!=e:indep.append({'context':ctx,'token':s,'expected':e,'candidate':cand})
    if (ctx,s) in examples:details.append({'config':label,'rounding':rounding,'context':ctx,'token':s,'baseline':base,'upstream':up,'candidate':cand})
   stats.append({'config':label,'rounding':rounding,'cases':len(rows),'candidate_baseline_differences':len(differences),'difference_examples':differences[:20],'upstream_rejects_baseline_valid':upstream_rejects_valid,'upstream_accepts_baseline_invalid':upstream_accepts_invalid,'upstream_changes_accepted_bits':upstream_value_changes,'upstream_nonfinite':nonfinite,'independent_checks':nindep,'independent_failures':indep})
 return stats,details
if __name__=='__main__':
 with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:out=list(pool.map(run,configs))
 stats=[s for a,b in out for s in a]; details=[d for a,b in out for d in b]
 result={'parser_git_blob':PARSER_SHA,'upstream_commit':'0047339dd4907c2790468f24d4433840c268f248','baseline':'c71ebf1e343169bd878b0fb08b5e7adb5bee6e94','compilers':{c:subprocess.check_output([c,'--version'],text=True).splitlines()[0] for c in compilers},'cases_per_run':len(cases),'configs':len(configs),'rounding_modes':roundings,'total_differential_comparisons':sum(s['cases'] for s in stats),'total_independent_checks':sum(s['independent_checks'] for s in stats),'candidate_baseline_differences':sum(s['candidate_baseline_differences'] for s in stats),'independent_failures':sum(len(s['independent_failures']) for s in stats),'stats':stats}
 (D/'results.json').write_text(json.dumps(result,indent=2,ensure_ascii=True)+'\n')
 with (D/'directed_results.csv').open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=list(details[0]));w.writeheader();w.writerows(details)
 print(json.dumps({k:v for k,v in result.items() if k!='stats'},indent=2))
 for s in stats:
  if s['candidate_baseline_differences'] or s['independent_failures']:print('DIFF',s)

 if result['candidate_baseline_differences'] or result['independent_failures']:
  raise SystemExit(1)
