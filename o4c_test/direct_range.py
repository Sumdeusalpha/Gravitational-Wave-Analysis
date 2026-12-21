"""Public GWOSC direct-range rescue; frozen matcher, catalog table GPS (0.1s).
No private RHCM source. Every acquisition is checked against HDF metadata and DQ flags."""
import json,sys,types,math,signal
from pathlib import Path
import numpy as np
import fsspec,h5py,aiohttp
from run_o4c import load_math,event_measure,atomic_json,EXPECTED,EVENTS,measure
M=json.loads(Path("o4c_test/o4c_public_gps.json").read_text())
assert [r["event"] for r in M["events"]]==EVENTS
class TS:
    def __init__(self,y,times):
        times=np.asarray(times);self.value=np.asarray(y);self.times=types.SimpleNamespace(value=times)
        self.sample_rate=types.SimpleNamespace(value=1./float(np.median(np.diff(times))))
def url(ifo,start):
    block=int(start)//(2**20)*(2**20)
    return f"https://gwosc.org/archive/data/O4c_4KHZ_R1/{block}/{ifo[0]}-{ifo}_GWOSC_O4c_4KHZ_R1-{start}-4096.hdf5"
def decode(xs):return [i.decode() if isinstance(i,bytes) else str(i) for i in xs]
def read(ifo,gps):
    left=gps-60;right=gps+60
    starts=range(int(math.floor(left/4096))*4096,int(math.floor(right/4096))*4096+1,4096)
    values=[];times=[];audit=[]
    for start in starts:
        u=url(ifo,start);l=max(left,start);r=min(right,start+4096)
        if r<l:continue
        with fsspec.open(u,'rb',block_size=2**20,cache_type='readahead',client_kwargs={'timeout':aiohttp.ClientTimeout(total=90)}) as remote:
            with h5py.File(remote,'r') as f:
                d=f['strain/Strain'];a=float(f['meta/GPSstart'][()]);dur=float(f['meta/Duration'][()]);dt=float(d.attrs['Xspacing'])
                if not (a==start and dur==4096 and float(d.attrs['Xstart'])==a and dt==1/4096 and len(d)==4096*4096):raise ValueError('HDF metadata disagrees with expected bulk path')
                i=max(0,int(math.floor((l-a)/dt)));j=min(len(d),int(math.ceil((r-a)/dt))+1)
                lo=max(0,int(math.floor(l-a)));hi=min(4096,int(math.floor(r-a))+1)
                q=f['quality/simple/DQmask'][lo:hi].astype(int)
                inj=f['quality/injections/Injmask'][lo:hi].astype(int)
                qn=decode(f['quality/simple/DQShortnames'][:]);injn=decode(f['quality/injections/InjShortnames'][:])
                qa={k:bool(np.all(q&(1<<b))) for b,k in enumerate(qn)}
                ia={k:bool(np.all(inj&(1<<b))) for b,k in enumerate(injn)}
                ok=all(qa[x] for x in ('DATA','CBC_CAT1','CBC_CAT2')) and ia['NO_CBC_HW_INJ']
                if not ok:raise ValueError('required DQ or NO_CBC_HW_INJ flag not set throughout acquisition: '+json.dumps({'dq':qa,'inj':ia}))
                x=d[i:j]
                values.append(x);times.append(a+np.arange(i,j)*dt)
                audit.append({'url':u,'file_gps_start':a,'file_duration':dur,'dq_all_set':qa,'no_inj_all_set':ia,'sliced_samples':int(len(x))})
    y=np.concatenate(values);t=np.concatenate(times)
    if not (np.isfinite(y).all() and np.all(np.diff(t)==1/4096)):raise ValueError('nonfinite or noncontiguous acquisition')
    return TS(y,t),audit
def timeout(*_):raise TimeoutError('direct-file attempt timeout')
def run(n):
    signal.signal(signal.SIGALRM,timeout)
    ns=load_math(TS);np.random.seed(20261221+n)
    out=Path(f"o4c_results/shard_{n}.json")
    rows=M['events'][n*10:(n+1)*10]
    result={'source_sha256':EXPECTED,'events':[x['event'] for x in rows],'access_method':'direct range HDF; GPS from official catalog rounded to 0.1 seconds','success':[],'errors':[]}
    for row in rows:
        label=row['event'];gps=row['gps']
        for ifo in ('H1','L1'):
            try:
                signal.alarm(240)
                tr,audit=read(ifo,gps)
                signal.alarm(0)
                x=event_measure(ns,tr,gps,label,ifo)
                x['data_quality']={'required_flags_passed':True,'files':audit}
                x['gps_precision_seconds']=.1
                # Timing sensitivity declared up front, not selecting the best offset.
                x['rounded_gps_sensitivity']=[{'offset_seconds':float(o),'result':measure(ns,ns['slice_window'](tr,gps+o-ns['ON_BEFORE'],gps+o+ns['ON_AFTER']),'ON_TIMING_SENSITIVITY',i)} for i,o in enumerate((-.05,.05))]
                result['success'].append(x)
                print(label,ifo,'SCORED',flush=True)
            except Exception as e:
                result['errors'].append({'event':label,'detector':ifo,'stage':'direct_read_or_analysis','error':f'{type(e).__name__}: {e}'})
                print(label,ifo,'FAILED',str(e),flush=True)
            finally:signal.alarm(0)
            atomic_json(out,result)
    print('SHARD',n,len(result['success']),'detector-events scored;',len(result['errors']),'failures',flush=True)
if __name__=='__main__':run(int(sys.argv[1]))
