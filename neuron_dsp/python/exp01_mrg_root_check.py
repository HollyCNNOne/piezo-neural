"""exp01 MRG 频响重查：用 root-finding 稳态，验证 9.5 Hz 截止是否仍存在。

原 exp01 用 warm-up（不收敛）线性化，得截止 9.5 Hz。这里改用 root-finding 精确稳态重算，
验证该截止是真实物理现象还是病态线性化的伪影。
"""
import sys
sys.path.insert(0, r"C:\Users\20248\Desktop\毕业设计_压电效应\pzneuro\src")
import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import root
from pzneuro.neural.membrane_mrg import (mrg_ion_current, mrg_gate_rhs,
    mrg_steady_state, V_REST_MRG, MRG_PARAMS, C_NODE, C_AXOLEMMA, RHO_PA, GAP_PA)

THETA0 = np.array([3000.0, 80.0, 10.0, 6.25e-4, 6.25e-3, 0.6, 1.7])

def build_mrg(theta, n_nodes=5, node_len_um=1.0):
    gNaf,gKs,gNap,Cmy,Gmy,gratio,a_um=theta
    prm=dict(MRG_PARAMS); prm["g_Naf"]=gNaf; prm["g_Ks"]=gKs; prm["g_Nap"]=gNap
    inter_um=100.0*(2.0*a_um)/gratio; L_cm=n_nodes*inter_um*1e-4
    node_len=node_len_um*1e-4; inter=inter_um*1e-4
    lengths,types=[],[]; x=0.0
    while x<L_cm-1e-12:
        Ln=min(node_len,L_cm-x); lengths.append(Ln); types.append(True); x+=Ln
        if x>=L_cm-1e-12: break
        Li=min(inter-node_len,L_cm-x); lengths.append(Li); types.append(False); x+=Li
    lengths=np.array(lengths); is_node=np.array(types,dtype=bool); N=len(lengths)
    a=a_um*1e-4; R_I=35.4/1000.0; rho_pa=RHO_PA/1000.0; gap=GAP_PA*1e-4
    A_a=2*np.pi*a*lengths; C_a=np.where(is_node,C_NODE,C_AXOLEMMA)
    a_my=a+gap; A_my=2*np.pi*a_my*lengths; C_my=np.full(N,Cmy)
    dx=0.5*(lengths[:-1]+lengths[1:])
    ga=np.pi*a**2/(R_I*dx); gp=2*np.pi*a*gap/(rho_pa*dx)
    gaL=np.concatenate([[0.0],ga]); gaR=np.concatenate([ga,[0.0]])
    gpL=np.concatenate([[0.0],gp]); gpR=np.concatenate([gp,[0.0]])
    def rhs(y):
        Vi=y[0:N]; Vp=y[N:2*N]; m=y[2*N:3*N]; h=y[3*N:4*N]; p=y[4*N:5*N]; s=y[5*N:6*N]
        Vax=Vi-Vp; i_ax=mrg_ion_current(Vax,m,h,p,s,is_node,params=prm)
        Vil=np.concatenate([[Vi[0]],Vi[:-1]]); Vir=np.concatenate([Vi[1:],[Vi[-1]]])
        ai=gaL*(Vil-Vi)+gaR*(Vir-Vi)
        Vpl=np.concatenate([[Vp[0]],Vp[:-1]]); Vpr=np.concatenate([Vp[1:],[Vp[-1]]])
        ap=gpL*(Vpl-Vp)+gpR*(Vpr-Vp); i_my=Gmy*Vp
        dVp=(ap+A_a*i_ax-A_my*i_my)/(C_my*A_my); dVp=np.where(is_node,0.0,dVp)
        dVi=(ai-A_a*i_ax)/(C_a*A_a)+dVp
        dm,dh,dp,ds=mrg_gate_rhs(Vax,m,h,p,s,is_node)
        return np.concatenate([dVi,dVp,dm,dh,dp,ds])
    return N,is_node,rhs,C_a

def jac(rhs,y0,eps=1e-6):
    n=len(y0); J=np.zeros((n,n)); f0=rhs(y0)
    for i in range(n):
        y=y0.copy(); y[i]+=eps; J[:,i]=(rhs(y)-f0)/eps
    return J

N,isn,rhs,Ca = build_mrg(THETA0)
m0,h0,p0,s0=mrg_steady_state(V_REST_MRG)
y0=np.concatenate([np.full(N,V_REST_MRG),np.zeros(N),np.full(N,m0),np.full(N,h0),np.full(N,p0),np.full(N,s0)])
yw=solve_ivp(lambda t,y:rhs(y),(0,2000),y0,method="BDF",rtol=1e-8,atol=1e-8).y[:,-1]
sol=root(rhs,yw,method="hybr",tol=1e-12)
yst=sol.x
print("root-finding steady state residual |rhs| = %.2e" % np.abs(rhs(yst)).max())
print("node Vi = %.3f mV" % yst[0:N][isn].mean())

A=jac(rhs,yst)
B=np.concatenate([1.0/Ca,np.zeros(5*N)]).reshape(-1,1)
ic=N//2
C=np.zeros(6*N); C[ic]=1.0; C[N+ic]=-1.0; C=C.reshape(1,-1)

freq=np.logspace(-1,4,300)   # 0.1 Hz - 10 kHz
mag=np.empty(len(freq)); I=np.eye(6*N)
for i,f in enumerate(freq):
    s=1j*2*np.pi*f*1e-3
    mag[i]=abs((C@np.linalg.solve(s*I-A,B))[0,0])

dc=mag[0]
mag_db=20*np.log10(mag/dc)
below=np.where(mag_db<=-3.0)[0]
fc=freq[below[0]] if len(below) else freq[-1]
below40=np.where(mag_db<=-40.0)[0]
fc40=freq[below40[0]] if len(below40) else freq[-1]
print("DC gain = %.4f" % dc)
print("-3dB cutoff = %.3f Hz  (原 exp01 结果 = 9.5 Hz)" % fc)
print("-40dB cutoff = %.3f Hz  (原 exp01 结果 = 2.46 kHz)" % fc40)
# 单调性检查
print("monotonic low-pass (no resonance peak):", bool(np.all(np.diff(mag) < 0)))
