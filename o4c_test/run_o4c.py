"""Public, read-only extension of the frozen lattice routine; no RHCM private source.
Candidate labels are a metadata shortlist, not an independently certified holdout.
"""
import ast, hashlib, json, math, os, sys
from pathlib import Path
import numpy as np
from scipy.signal import find_peaks

BASE = Path("gw_constant_lattice_analysis.py")
EXPECTED = "b12d645da569f33c3671e97fee3bf40efe649e42653a2b0b662724eb2d408594"
EVENTS = json.loads(Path("o4c_test/events.json").read_text())
ASSIGNS = {"known_constants","ATOL","RTOL","TOLERANCE_SWEEP","ON_BEFORE","ON_AFTER",
           "OFF1_START","OFF1_END","OFF2_START","OFF2_END","N_PHASE_SURR","N_SHUFFLE_SURR","SHUFFLE_SEGMENT_SECONDS"}
FUNCTIONS = {"compute_amplitude_ratios","compute_time_ratios","count_constant_matches",
             "build_feature_vector_from_ratios","make_phase_scrambled_surrogate","make_segment_shuffled_surrogate","slice_window"}

def load_math(TimeSeries):
    raw = BASE.read_bytes()
    assert hashlib.sha256(raw).hexdigest() == EXPECTED, "frozen public source hash mismatch"
    parsed = ast.parse(raw)
    nodes = [n for n in parsed.body if
             (isinstance(n, ast.Assign) and any(isinstance(t,ast.Name) and t.id in ASSIGNS for t in n.targets))
             or (isinstance(n,ast.FunctionDef) and n.name in FUNCTIONS)]
    ns = {"np":np,"find_peaks":find_peaks,"TimeSeries":TimeSeries}
    exec(compile(ast.Module(body=nodes,type_ignores=[]), str(BASE), "exec"), ns)
    return ns

def measure(ns, strain, window, ordinal):
    aa = ns["compute_amplitude_ratios"](strain)
    tt = ns["compute_time_ratios"](strain)
    ratios = [x[np.isfinite(x)] for x in aa+tt]
    all_ratios = np.concatenate(ratios)
    if not all_ratios.size:
        raise ValueError("no ratios")
    count = ns["count_constant_matches"]
    # Original signed amplitude and time ratios and exact tolerance settings.
    sweep = {str(t):count(all_ratios,rtol=0,atol=t) for t in ns["TOLERANCE_SWEEP"]}
    return {"window":window,"ordinal":ordinal,"n_ratios":int(all_ratios.size),
            "n_by_domain":[int(x.size) for x in ratios],"counts":count(all_ratios),
            "tolerance_sweep":sweep,"features":ns["build_feature_vector_from_ratios"](ratios)}

def event_measure(ns, strain, gps, label, ifo):
    times = strain.times.value
    if len(times) < 2 or times[0] > gps-59.9 or times[-1] < gps+59.9 or not np.isfinite(strain.value).all():
        raise ValueError("invalid or incomplete strain")
    sl = ns["slice_window"]
    on = sl(strain,gps-ns["ON_BEFORE"],gps+ns["ON_AFTER"])
    rows = [measure(ns,on,"ON",0)]
    for name,left,right in [("OFF1",ns["OFF1_START"],ns["OFF1_END"]),("OFF2",ns["OFF2_START"],ns["OFF2_END"])]:
        rows.append(measure(ns,sl(strain,gps+left,gps+right),name,0))
    for i,offset in enumerate([-45,-35,-25,25,35,45]):
        rows.append(measure(ns,sl(strain,gps+offset-ns["ON_BEFORE"],gps+offset+ns["ON_AFTER"]),"MATCHED_OFF",i))
    for i in range(ns["N_PHASE_SURR"]):
        rows.append(measure(ns,ns["make_phase_scrambled_surrogate"](on),"NULL_PHASE",i))
    for i in range(ns["N_SHUFFLE_SURR"]):
        rows.append(measure(ns,ns["make_segment_shuffled_surrogate"](on,ns["SHUFFLE_SEGMENT_SECONDS"]),"NULL_SHUFFLE",i))
    legacy = {name:ns["count_constant_matches"](x) for name,x in zip(["AMP_P2P","AMP_P2D","AMP_D2D"],ns["compute_amplitude_ratios"](strain))}
    return {"event":label,"detector":ifo,"gps":float(gps),"sample_rate":float(strain.sample_rate.value),
            "data_quality":"coverage and finite samples checked; official DQ segments not independently certified",
            "legacy_120s":legacy,"windows":rows}

def atomic_json(path,obj):
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj,allow_nan=False,indent=2))
    tmp.replace(path)

def run(shard):
    from gwosc.datasets import event_gps
    from gwpy.timeseries import TimeSeries
    import signal
    def timeout(*_): raise TimeoutError("data fetch exceeded 180 s")
    signal.signal(signal.SIGALRM,timeout)
    ns=load_math(TimeSeries)
    np.random.seed(20261221+shard)
    subset=EVENTS[shard*10:(shard+1)*10]
    out=Path(f"o4c_results/shard_{shard}.json")
    result={"source_sha256":EXPECTED,"events":subset,"success":[],"errors":[]}
    for label in subset:
        try:
            signal.alarm(180)
            gps=event_gps(label,catalog="GWTC-6.0")
        except Exception as e:
            result["errors"].append({"event":label,"stage":"gps","error":str(e)})
            atomic_json(out,result);continue
        finally: signal.alarm(0)
        for ifo in ("H1","L1"):
            try:
                signal.alarm(180)
                strain=TimeSeries.fetch_open_data(ifo,gps-60,gps+60,cache=False)
                signal.alarm(0)
                result["success"].append(event_measure(ns,strain,gps,label,ifo))
                print(label,ifo,"SCORED",flush=True)
            except Exception as e:
                result["errors"].append({"event":label,"detector":ifo,"stage":"strain_or_analysis","error":str(e)})
                print(label,ifo,"FAILED",type(e).__name__,str(e),flush=True)
            finally: signal.alarm(0)
            atomic_json(out,result)
    print(f"SHARD {shard}: {len(result['success'])} detector-events scored, {len(result['errors'])} failures",flush=True)

def summarize():
    from sklearn.metrics import balanced_accuracy_score, recall_score, accuracy_score
    from sklearn.model_selection import GroupShuffleSplit
    from sklearn.ensemble import RandomForestClassifier
    paths=sorted(Path("o4c_results").rglob("shard_*.json"))
    shards=[json.loads(p.read_text()) for p in paths]
    success=[x for s in shards for x in s["success"]]
    errors=[x for s in shards for x in s["errors"]]
    out={"status":"NO_NEW_DATA_SCORED" if not success else "NEW_DATA_SCORED_CONDITIONAL_METADATA_SHORTLIST",
         "source_sha256":EXPECTED,"requested_candidates":len(EVENTS),
         "shards_received":len(shards),"physical_events_scored":len(set(x["event"] for x in success)),
         "detector_events_scored":len(success),"errors":errors,"notes":[
         "Original 47 constants, tolerance and extrema functions unchanged.",
         "No exact private prior-analysis manifest or independent official data-quality verification.",
         "Matched equal-duration windows and rates are additional controls; archived pooled-ON Monte Carlo is not independent evidence.",
         "A fixed absolute tolerance conflates tiny dimensional values; report these as numerical matches only."]}
    if success:
        keys=list(success[0]["windows"][0]["counts"])
        for kind in ("MATCHED_OFF","NULL_PHASE","NULL_SHUFFLE"):
            by_event={}
            for x in success:
                on=x["windows"][0]; off=[w for w in x["windows"] if w["window"]==kind]
                y=np.array([on["counts"][c]/on["n_ratios"] for c in keys])
                z=np.mean([[w["counts"][c]/w["n_ratios"] for c in keys] for w in off],axis=0)
                by_event.setdefault(x["event"],[]).append(y-z)
            D=np.array([np.mean(v,axis=0) for v in by_event.values()])
            obs=D.mean(axis=0); rng=np.random.default_rng(42)
            null=(rng.choice([-1,1],size=(10000,len(D))) @ D)/len(D)
            pv=(1+(np.abs(null)>=np.abs(obs)).sum(axis=0))/10001
            order=np.argsort(pv); adj=np.empty_like(pv)
            adj[order]=np.minimum(1,np.minimum.accumulate((pv[order]*len(pv)/np.arange(1,len(pv)+1))[::-1])[::-1])
            out[kind]=[{"constant":c,"paired_event_rate_difference":float(a),"p":float(p),"BH_q":float(q)} for c,a,p,q in zip(keys,obs,pv,adj)]
        X=[];y=[];groups=[]
        for x in success:
            for w in x["windows"]:
                if w["window"] in ("ON","MATCHED_OFF","NULL_PHASE","NULL_SHUFFLE"):
                    X.append(w["features"]);y.append(int(w["window"]=="ON"));groups.append(x["event"])
        X=np.array(X);y=np.array(y); groups=np.array(groups)
        scores=[]
        if len(set(groups))>=4:
            for a,b in GroupShuffleSplit(n_splits=5,test_size=.25,random_state=42).split(X,y,groups):
                mdl=RandomForestClassifier(n_estimators=200,random_state=42,class_weight="balanced",n_jobs=2).fit(X[a],y[a])
                pred=mdl.predict(X[b])
                scores.append({"accuracy":float(accuracy_score(y[b],pred)),"balanced_accuracy":float(balanced_accuracy_score(y[b],pred)),"ON_recall":float(recall_score(y[b],pred,zero_division=0))})
        out["grouped_classifier_additional_balanced_control"]=scores
    atomic_json(Path("o4c_results/summary.json"),out)
    print(json.dumps({k:v for k,v in out.items() if k not in ("errors","MATCHED_OFF","NULL_PHASE","NULL_SHUFFLE")},indent=2))
    if not success: sys.exit(2)

if __name__=="__main__":
    if sys.argv[1]=="summary": summarize()
    else: run(int(sys.argv[1]))
