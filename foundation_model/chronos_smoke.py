# Quick test of the Chronos API on a GPU node with random data:
# output shapes, and time per 1024 series for Bolt and Chronos-2.
import numpy as np, torch, time
from chronos import BaseChronosPipeline, Chronos2Pipeline
H=12
x=np.random.rand(8,2016).astype(np.float32)*300; x[0,:50]=np.nan
p=BaseChronosPipeline.from_pretrained("amazon/chronos-bolt-small", device_map="cuda", torch_dtype=torch.float32)
q,_=p.predict_quantiles(torch.tensor(x), prediction_length=H, quantile_levels=[0.5])
print("bolt", type(q), q.shape)
t=time.time(); xb=torch.tensor(np.random.rand(1024,2016).astype(np.float32))
q,_=p.predict_quantiles(xb, prediction_length=H, quantile_levels=[0.5]); print("bolt 1024 series", time.time()-t, "s")
p2=Chronos2Pipeline.from_pretrained("amazon/chronos-2", device_map="cuda")
inp=[{"target":x[i],"past_covariates":{"anchor":x[i]*0.9},"future_covariates":{"anchor":np.ones(H,np.float32)*100}} for i in range(8)]
q,_=p2.predict_quantiles(inp, prediction_length=H, quantile_levels=[0.5])
print("c2", type(q), len(q), q[0].shape)
inp=[{"target":np.random.rand(2016).astype(np.float32),"past_covariates":{"anchor":np.random.rand(2016).astype(np.float32)},"future_covariates":{"anchor":np.random.rand(H).astype(np.float32)}} for i in range(1024)]
t=time.time(); q,_=p2.predict_quantiles(inp, prediction_length=H, quantile_levels=[0.5]); print("c2 future 1024 series", time.time()-t, "s")
inp=[{"target":np.random.rand(2016).astype(np.float32)} for i in range(1024)]
t=time.time(); q,_=p2.predict_quantiles(inp, prediction_length=H, quantile_levels=[0.5]); print("c2 plain 1024 series", time.time()-t, "s")
