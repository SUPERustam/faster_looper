from common import *
def sample(m,d,n,starts):
    vals=[];done=[]
    hook=m.model.norm.register_forward_hook(lambda mod,a,o:vals.append(o))
    for j in starts:
        x=prompts(d,1,n,j)[0][:,:n].cuda()
        vals.clear()
        fwd(m,x)
        assert len(vals)==4
        done.append(torch.cat(vals,0))
    hook.remove()
    return torch.cat(done,1)
def grams(a,b):
    # Compute FP64 moments directly for the ridge solve
    a=a.flatten(0,-2).double()
    b=b.flatten(0,-2).double()
    return a.T@a/len(a),a.T@b/len(a)
def solve(g,rho):
    x,y=g
    mat=x+torch.eye(x.shape[-1],device=x.device)*x.diag().mean()*rho
    z=torch.linalg.cholesky(mat)
    w=torch.linalg.solve_triangular(z,y,upper=False)
    e,v=torch.linalg.eigh(w.T@w)
    v=v.flip(1)
    left=torch.linalg.solve_triangular(z.T,w@v,upper=True)
    return left.float(),v.mT.float(),e.flip(0).float()
def forecast(x,w,r,steps):
    a,b=w[0][:,:r].contiguous(),w[1][:r].contiguous()
    z=x@a
    if steps>1:
        T=torch.eye(r,device=x.device)+b@a
        t=z
        for j in range(1,steps):
            t=t@T;z=z+t
    return z@b
def assess_dyn(m,v,names):
    def head(x):
        return torch.cat([m.lm_head(t.bfloat16()).argmax(-1) for t in x.split(1024)])
    target=head(v[3])
    for name,p in names.items():
        matches=torch.stack([head(h)==target for h in p])
        lag=(~matches*torch.arange(1,4,device=v.device)[:,None]).amax(0)
        row=dict(name=name,count=len(target),agree=matches.sum(1).tolist(),last=torch.bincount(lag,minlength=4).tolist(),depth=float(1+lag.float().mean()),
                 errors=[float((h-v[3]).norm()/v[3].norm()) for h in p])
        print(name,round(row['depth'],5),row['agree'])
        record('forecast',**row)
        yield row

