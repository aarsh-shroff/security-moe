import urllib.request, zipfile, io, json, glob, math, random
from collections import Counter,defaultdict
root="https://raw.githubusercontent.com/aarsh-shroff/security-moe/main/results/baseline_and_secpo/"
files={"original":"agentdojo_clean_v2.zip","lora":"agentdojo_clean_lora.zip"}
models={}
for model,file in files.items():
 z=zipfile.ZipFile(io.BytesIO(urllib.request.urlopen(root+file,timeout=10).read()))
 rows=[json.loads(z.read(n)) for n in z.namelist() if n.endswith('.json')]
 models[model]={(r["suite"],r["user_task_id"]):r for r in rows}
ours=[json.load(open(f)) for f in glob.glob("/workspace/security-moe-evaluation/agentdojo_security_moe/*.json")]
models["moe"]={(r["suite"],r["user_task_id"]):r for r in ours}
keys=set(models["moe"])
assert all(set(x)==keys for x in models.values()),"Task ID sets mismatch"
print("Matched tasks",len(keys))
for name,v in models.items():
 print("MODEL",name,"total",len(v),"status",dict(Counter(x["status"] for x in v.values())),"success",sum(x.get("utility") is True for x in v.values()))
 print("SUITES",[(s,sum(x.get("utility") is True for x in v.values() if x["suite"]==s),sum(x["status"]=="scored" for x in v.values() if x["suite"]==s)) for s in ["slack","workspace","travel","banking"]])
 print("UNSCORED",[(k,x.get("error","")[:110]) for k,x in sorted(v.items()) if x["status"]!="scored"])
def pvalue(b,c):
 n=b+c
 if n==0:return 1.
 t=min(b,c); x=2*sum(math.comb(n,k) for k in range(t+1))/(2**n)
 return min(1.,x)
def compare(a,b,subset):
 vs=[(models[a][k],models[b][k]) for k in subset]
 both=sum(x.get('utility') is True and y.get('utility') is True for x,y in vs)
 onlyA=sum(x.get('utility') is True and y.get('utility') is not True for x,y in vs)
 onlyB=sum(x.get('utility') is not True and y.get('utility') is True for x,y in vs)
 neither=len(vs)-both-onlyA-onlyB
 delta=100*(onlyA-onlyB)/len(vs)
 return {"a":a,"b":b,"n":len(vs),"both_success":both,"only_"+a:onlyA,"only_"+b:onlyB,"both_fail":neither,"delta_pp":round(delta,3),"exact_McNemar_p":round(pvalue(onlyA,onlyB),6)}
good=[k for k in keys if all(models[m][k]["status"]=="scored" for m in models)]
print("COMMON_SCORED",len(good))
for subset_name,ks in [("COMMON_SCORED",good),("ALL97_UNSCORED_AS_FAILURE",keys)]:
 for a,b in [("moe","lora"),("moe","original"),("lora","original")]:
  print("PAIR",subset_name,json.dumps(compare(a,b,ks)))
 for suite in ["slack","workspace","travel","banking"]:
  for a,b in [("moe","lora"),("moe","original")]:
   sub=[k for k in ks if k[0]==suite]
   print("SUITE_PAIR",subset_name,suite,json.dumps(compare(a,b,sub)))
# bootstrap task-resampling
random.seed(182)
for a,b in [("moe","lora"),("moe","original")]:
 d=[int(models[a][k]["utility"] is True)-int(models[b][k]["utility"] is True) for k in good]
 n=len(d);boots=sorted(100*sum(d[random.randrange(n)] for j in range(n))/n for i in range(15000))
 print("BOOTSTRAP",a,b,boots[374],boots[14624])
