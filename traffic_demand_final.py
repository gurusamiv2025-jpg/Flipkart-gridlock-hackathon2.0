

import pandas as pd
import numpy as np
from lightgbm import LGBMRegressor, early_stopping, log_evaluation
from catboost import CatBoostRegressor
from sklearn.preprocessing import LabelEncoder
from sklearn.neighbors import BallTree
from sklearn.ensemble import ExtraTreesRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import r2_score
from numpy.linalg import lstsq
import warnings
warnings.filterwarnings('ignore')

try:
    from xgboost import XGBRegressor
    HAS_XGB = True
except ImportError:
    HAS_XGB = False
    print("XGBoost not available")

DATA = 'dataset'
train = pd.read_csv(f'{DATA}/train.csv')
test  = pd.read_csv(f'{DATA}/test.csv')

ts_order  = [f"{h}:{m}" for h in range(24) for m in [0, 15, 30, 45]]
ts_to_idx = {ts: i for i, ts in enumerate(ts_order)}

for df in [train, test]:
    df['hour']   = df['timestamp'].str.split(':').str[0].astype(int)
    df['minute'] = df['timestamp'].str.split(':').str[1].astype(int)
    df['ts_idx'] = df['timestamp'].map(ts_to_idx)

train48 = train[train['day'] == 48].copy()
train49 = train[train['day'] == 49].copy()

anchor_ts = ['0:0','0:15','0:30','0:45','1:0','1:15','1:30','1:45','2:0']
anchor_idx_map = {ts: i for i, ts in enumerate(anchor_ts)}

t48_lu = train48.set_index(['geohash','timestamp'])['demand']
t49_lu = train49.set_index(['geohash','timestamp'])['demand']
t48_geo = train48.groupby('geohash')['demand'].mean()
t49_geo = train49.groupby('geohash')['demand'].mean()
global48 = train48['demand'].mean()
global49 = train49['demand'].mean()
global_scale = global49 / (global48 + 1e-9)

d48_weather_lu = train48.set_index(['geohash','timestamp'])['Weather']
d48_temp_lu    = train48.set_index(['geohash','timestamp'])['Temperature']

weather_cats = ['Sunny','Rainy','Foggy','Snowy','_nan_']
weather_enc  = {w: i for i, w in enumerate(weather_cats)}
def enc_w(s): return weather_enc.get(s, len(weather_cats)) if not pd.isna(s) else weather_enc['_nan_']

all_geo = sorted(set(train['geohash']) | set(test['geohash']))

# ---- Scale estimation ----
d48_anchor = train48[train48['timestamp'].isin(anchor_ts)].groupby('geohash')['demand'].mean()
geo_scale  = (t49_geo + 1e-6) / (d48_anchor + 1e-6)
geo_shift  = t49_geo - d48_anchor

# Exponential weighted scale (more weight to recent anchor)
exp_wts = np.exp(np.arange(9)); exp_wts /= exp_wts.sum()
exp_scale = {}
for geo in all_geo:
    d48_v = np.array([t48_lu.get((geo,ts), np.nan) for ts in anchor_ts])
    d49_v = np.array([t49_lu.get((geo,ts), np.nan) for ts in anchor_ts])
    ok = (~np.isnan(d48_v)) & (~np.isnan(d49_v)) & (d48_v > 1e-8)
    if ok.sum() > 0:
        exp_scale[geo] = float(np.average(d49_v[ok]/d48_v[ok], weights=exp_wts[ok]))
    else:
        exp_scale[geo] = float(geo_scale.get(geo, global_scale))

# OLS per-geohash
per_geo_ols = {}
global_ols_a, global_ols_b = float(global_scale), 0.0
for geo in all_geo:
    d48_v = np.array([t48_lu.get((geo,ts), np.nan) for ts in anchor_ts])
    d49_v = np.array([t49_lu.get((geo,ts), np.nan) for ts in anchor_ts])
    ok = (~np.isnan(d48_v)) & (~np.isnan(d49_v))
    if ok.sum() >= 2:
        X = np.column_stack([d48_v[ok], np.ones(ok.sum())])
        y = d49_v[ok]
        try:
            coef,_,_,_ = lstsq(X, y, rcond=None)
            a = float(np.clip(coef[0], 0.0, 5.0))
            b = float(np.clip(coef[1], -0.5, 0.5))
            yh = X @ coef
            r2f = float(1 - np.sum((y-yh)**2)/(np.sum((y-y.mean())**2)+1e-12))
            per_geo_ols[geo] = (a, b, r2f)
        except: per_geo_ols[geo] = (float(geo_scale.get(geo, global_scale)), 0.0, 0.0)
    else: per_geo_ols[geo] = (float(geo_scale.get(geo, global_scale)), 0.0, 0.0)

# Decode geohash
def decode_geohash(gh):
    b32 = '0123456789bcdefghjkmnpqrstuvwxyz'
    bits = [b for c in gh for b in [(b32.index(c)>>i)&1 for i in range(4,-1,-1)]]
    def bv(bl,lo,hi):
        for b in bl: mid=(lo+hi)/2; lo,hi=(mid,hi) if b else (lo,mid)
        return (lo+hi)/2
    return bv(bits[1::2],-90,90), bv(bits[0::2],-180,180)

cl = [decode_geohash(g) for g in all_geo]
gc = pd.DataFrame({'geohash':all_geo,'lat':[c[0] for c in cl],'lon':[c[1] for c in cl]}).set_index('geohash')

for p in [3,4,5,6]: train48[f'p{p}']=train48['geohash'].str[:p]; train49[f'p{p}']=train49['geohash'].str[:p]

geo_s = train48.groupby('geohash')['demand'].agg(['mean','std','median','max','min','skew']); geo_s.columns=[f'g_{c}' for c in geo_s.columns]
ts_s  = train48.groupby('timestamp')['demand'].agg(['mean','std','median']); ts_s.columns=['ts_mean','ts_std','ts_med']
gh_s  = train48.groupby(['geohash','hour'])['demand'].agg(['mean','std','median','max']); gh_s.columns=['gh_mean','gh_std','gh_med','gh_max']
w_s   = train.groupby('Weather')['demand'].agg(['mean','std']); w_s.columns=['w_mean','w_std']
r_s   = train.groupby('RoadType')['demand'].agg(['mean','std']); r_s.columns=['r_mean','r_std']
temp_geo = train.groupby('geohash')['Temperature'].agg(['mean','std']).rename(columns={'mean':'temp_geo_mean','std':'temp_geo_std'})
wts_s = train48.groupby(['Weather','timestamp'])['demand'].mean().reset_index(); wts_s.columns=['Weather','timestamp','w_ts_mean']
rh_s  = train48.groupby(['RoadType','hour'])['demand'].mean().reset_index(); rh_s.columns=['RoadType','hour','r_h_mean']
t48_gh_rel=(train48.groupby(['geohash','hour'])['demand'].mean()/(t48_geo+1e-9)).reset_index(); t48_gh_rel.columns=['geohash','hour','gh_rel']
d49_gh_rel=(train49.groupby(['geohash','hour'])['demand'].mean()/(t49_geo+1e-9)).reset_index(); d49_gh_rel.columns=['geohash','hour','d49gh_rel']
d48_peak=train48.groupby('geohash')['demand'].max()
d48_morning=train48[train48['hour'].between(6,9)].groupby('geohash')['demand'].mean()
d48_afternoon=train48[train48['hour'].between(10,13)].groupby('geohash')['demand'].mean()

def safe_mode(x): m=x.dropna(); return m.mode()[0] if len(m)>0 else np.nan
d49_anchor_temp=train49.groupby('geohash')['Temperature'].mean().rename('d49_anchor_temp')
d49_anchor_wea =train49.groupby('geohash')['Weather'].agg(safe_mode)
w_global = train.groupby('Weather')['demand'].mean()

ts_weather_demand={}; ts_global_demand={}
for ts,grp in train48.groupby('timestamp'):
    ts_global_demand[ts]=grp['demand'].mean()
    ts_weather_demand[ts]=grp.dropna(subset=['Weather']).groupby('Weather')['demand'].mean().to_dict()
ts_temp_slope={}
for ts,grp in train48.groupby('timestamp'):
    g=grp.dropna(subset=['Temperature'])
    ts_temp_slope[ts]=float(np.polyfit(g['Temperature'].values,g['demand'].values,1)[0]) if len(g)>=8 else 0.0

glist=list(gc.index); brad=np.deg2rad(gc[['lat','lon']].loc[glist].values)
bt=BallTree(brad,metric='haversine'); _,nix=bt.query(brad,k=13)
gnbr={g:nix[i][1:] for i,g in enumerate(glist)}
gd48=geo_s['g_mean']
gnbr_gm={g:np.nanmean([gd48.get(glist[j],np.nan) for j in ni]) for g,ni in gnbr.items()}
gnbr_d49={g:np.nanmean([t49_geo.get(glist[j],np.nan) for j in ni]) for g,ni in gnbr.items()}
gnbr_scale={g:np.nanmean([geo_scale.get(glist[j],np.nan) for j in ni]) for g,ni in gnbr.items()}
gnbr_ols_a={g:np.nanmean([per_geo_ols.get(glist[j],(global_ols_a,0,0))[0] for j in ni]) for g,ni in gnbr.items()}
gnbr_ols_b={g:np.nanmean([per_geo_ols.get(glist[j],(global_ols_a,0,0))[1] for j in ni]) for g,ni in gnbr.items()}
ts_geo_d={}
for (g,ts),v in t48_lu.items(): ts_geo_d.setdefault(ts,{})[g]=v
def nbr_ts_lookup(geos,tss):
    m,x=[],[]
    for g,ts in zip(geos,tss):
        vals=[ts_geo_d.get(ts,{}).get(glist[j],np.nan) for j in gnbr.get(g,[])]
        v=[a for a in vals if not np.isnan(a)]
        m.append(np.mean(v) if v else np.nan); x.append(np.max(v) if v else np.nan)
    return m,x

ps={}
for p in [3,4,5,6]:
    ps[p]=train48.groupby(f'p{p}')['demand'].mean().rename(f'p{p}_m')
    tmp=train48.groupby([f'p{p}','timestamp'])['demand'].mean().reset_index(); tmp.columns=[f'p{p}','timestamp',f'p{p}_ts']; ps[f'{p}ts']=tmp
    ps[f'd49p{p}']=train49.groupby(f'p{p}')['demand'].mean().rename(f'd49p{p}_m')

per_ts_ratio={}
for ts in anchor_ts:
    d48_ts=train48[train48['timestamp']==ts].groupby('geohash')['demand'].mean()
    d49_ts=train49[train49['timestamp']==ts].groupby('geohash')['demand'].mean()
    per_ts_ratio[ts]=(d49_ts+1e-6)/(d48_ts+1e-6)
per_geo_ts_ratio_mean=pd.DataFrame(per_ts_ratio).mean(axis=1); per_geo_ts_ratio_mean.index.name='geohash'; per_geo_ts_ratio_mean.name='d49_ts_ratio'

d49_trends={}
for geo,grp in train49.groupby('geohash'):
    g=grp.copy(); g['ai']=g['timestamp'].map(anchor_idx_map); g=g.dropna(subset=['ai'])
    if len(g)>=2: b=np.polyfit(g['ai'].values,g['demand'].values,1); d49_trends[geo]=(float(b[0]),float(b[1]))
    elif len(g)==1: d49_trends[geo]=(0.0,float(g['demand'].values[0]))

late_anchor=['1:0','1:15','1:30','1:45','2:0']; late_idx={ts:i for i,ts in enumerate(late_anchor)}
d49_late_slope={}
for geo,grp in train49.groupby('geohash'):
    g=grp[grp['timestamp'].isin(late_anchor)].copy(); g['ai']=g['timestamp'].map(late_idx); g=g.dropna(subset=['ai'])
    d49_late_slope[geo]=float(np.polyfit(g['ai'].values,g['demand'].values,1)[0]) if len(g)>=2 else 0.0

d49_slope_ser=pd.Series({g:d49_trends.get(g,(0,0))[0] for g in all_geo},name='d49_slope'); d49_slope_ser.index.name='geohash'
d49_late_ser=pd.Series(d49_late_slope,name='d49_late_slope'); d49_late_ser.index.name='geohash'
ols_a_ser=pd.Series({g:per_geo_ols[g][0] for g in all_geo},name='ols_a'); ols_a_ser.index.name='geohash'
ols_b_ser=pd.Series({g:per_geo_ols[g][1] for g in all_geo},name='ols_b'); ols_b_ser.index.name='geohash'
ols_r_ser=pd.Series({g:per_geo_ols[g][2] for g in all_geo},name='ols_r2_fit'); ols_r_ser.index.name='geohash'
exp_ser=pd.Series(exp_scale,name='exp_scale'); exp_ser.index.name='geohash'

d49s=(pd.DataFrame({'d49_mean':t49_geo,'d49_std':t49_lu.groupby('geohash').std(),'d49_max':t49_lu.groupby('geohash').max(),'d49_min':t49_lu.groupby('geohash').min()})
      .join(d49_slope_ser).join(d49_late_ser).join(per_geo_ts_ratio_mean)
      .join(d49_anchor_temp).join(ols_a_ser).join(ols_b_ser).join(ols_r_ser).join(exp_ser).reset_index())
for ts in anchor_ts: d49s['r49_'+ts.replace(':','_')]=d49s['geohash'].map(lambda g,t=ts:t49_lu.get((g,t),np.nan))
d48_at2=train48[train48['timestamp']=='2:0'].set_index('geohash')['demand']
d49_at2=train49[train49['timestamp']=='2:0'].set_index('geohash')['demand']
geo_ratio_at2=d49_at2/(d48_at2+1e-9)

def featurize(df):
    df=df.copy()
    df['tod']=df['hour']*60+df['minute']
    df['hsin']=np.sin(2*np.pi*df['hour']/24); df['hcos']=np.cos(2*np.pi*df['hour']/24)
    df['tsin']=np.sin(2*np.pi*df['tod']/(24*60)); df['tcos']=np.cos(2*np.pi*df['tod']/(24*60))
    df['msin']=np.sin(2*np.pi*df['minute']/60); df['mcos']=np.cos(2*np.pi*df['minute']/60)
    df['lat']=df['geohash'].map(gc['lat']); df['lon']=df['geohash'].map(gc['lon'])
    df['hour_block']=df['hour']//3
    for p in [3,4,5,6]: df[f'p{p}']=df['geohash'].str[:p]
    df['lv']=(df['LargeVehicles']=='Allowed').astype(int); df['lm']=(df['Landmarks']=='Yes').astype(int)

    df=(df.merge(geo_s,on='geohash',how='left').merge(ts_s,on='timestamp',how='left')
          .merge(w_s,on='Weather',how='left').merge(r_s,on='RoadType',how='left')
          .merge(gh_s,on=['geohash','hour'],how='left').merge(t48_gh_rel,on=['geohash','hour'],how='left')
          .merge(d49_gh_rel,on=['geohash','hour'],how='left').merge(temp_geo,on='geohash',how='left')
          .merge(wts_s,on=['Weather','timestamp'],how='left').merge(rh_s,on=['RoadType','hour'],how='left'))

    df['temp_fill']=df['Temperature'].fillna(df['temp_geo_mean'])
    df['temp_delta']=df['Temperature']-df['temp_geo_mean']
    df['temp_x_ts']=df['temp_fill']*df['ts_mean']
    df['temp_x_hour']=df['temp_fill']*df['hour']

    df['h0']=[t48_lu.get((g,t),np.nan) for g,t in zip(df['geohash'],df['timestamp'])]
    for lag in [1,2,3,4,6,8,12,16,20,24]:
        lt=df['timestamp'].apply(lambda t:ts_order[ts_to_idx[t]-lag] if ts_to_idx.get(t,0)>=lag else None)
        df[f'hl{lag}']=[t48_lu.get((g,t),np.nan) if t else np.nan for g,t in zip(df['geohash'],lt)]
    df['hroll4']=df[['hl1','hl2','hl3','hl4']].mean(axis=1)
    df['hroll8']=df[['hl1','hl2','hl3','hl4','hl6','hl8']].mean(axis=1)
    df['hroll12']=df[['hl1','hl2','hl3','hl4','hl6','hl8','hl12']].mean(axis=1)
    df['d48_peak']=df['geohash'].map(d48_peak); df['d48_morning']=df['geohash'].map(d48_morning)
    df['d48_afternoon']=df['geohash'].map(d48_afternoon); df['d48_ma_ratio']=df['d48_morning']/(df['d48_afternoon']+1e-9)
    df['h0_vs_peak']=df['h0']/(df['d48_peak']+1e-9)

    df['d48_weather_at_ts']=[d48_weather_lu.get((g,t),np.nan) for g,t in zip(df['geohash'],df['timestamp'])]
    df['d48_temp_at_ts']=[d48_temp_lu.get((g,t),np.nan) for g,t in zip(df['geohash'],df['timestamp'])]
    df['d48_temp_at_ts']=df['d48_temp_at_ts'].astype(float)
    df['temp_change_d48_to_d49']=df['temp_fill']-df['d48_temp_at_ts'].fillna(df['temp_geo_mean'])
    df['weather_enc_d48']=df['d48_weather_at_ts'].map(enc_w).fillna(len(weather_cats))
    df['weather_enc_d49']=df['Weather'].map(enc_w).fillna(len(weather_cats))
    df['w_factor_d48']=df['d48_weather_at_ts'].map(w_global).fillna(global49)
    df['w_factor_d49']=df['Weather'].map(w_global).fillna(global49)
    df['w_factor_ratio']=df['w_factor_d49']/(df['w_factor_d48']+1e-9)
    df['h0_weather_adj']=(df['h0']*df['w_factor_ratio']).clip(0,1)

    df=df.merge(d49s,on='geohash',how='left')
    df['ols_a']=df['ols_a'].fillna(global_ols_a); df['ols_b']=df['ols_b'].fillna(global_ols_b)
    df['ols_pred']=(df['ols_a']*df['h0']+df['ols_b']).clip(0,1)
    df['nbr_ols_a']=df['geohash'].map(gnbr_ols_a).fillna(global_ols_a)
    df['nbr_ols_b']=df['geohash'].map(gnbr_ols_b).fillna(global_ols_b)
    df['nbr_ols_pred']=(df['nbr_ols_a']*df['h0']+df['nbr_ols_b']).clip(0,1)
    r2q=df['ols_r2_fit'].clip(0,1).fillna(0)
    df['blended_ols']=r2q*df['ols_pred']+(1-r2q)*df['nbr_ols_pred']

    df['scale49']=df['geohash'].map(geo_scale).fillna(global_scale)
    df['exp_scale_g']=df['geohash'].map(exp_scale).fillna(global_scale)
    df['nbr_scale49']=df['geohash'].map(gnbr_scale)
    df['base_scale']=df['h0']*df['scale49']
    df['base_exp']=df['h0']*df['exp_scale_g']
    df['base_nbr']=df['h0']*df['nbr_scale49'].fillna(global_scale)
    df['base_glob']=df['h0']*global_scale
    df['log_scale49']=np.log1p(df['scale49'].clip(lower=0))
    df['scale49_minus1']=df['scale49']-1.0

    df['h0_lvl']=df['h0']*(df['d49_mean']/(df['g_mean']+1e-9))
    df['h0_add']=df['h0']+(df['d49_mean']-df['g_mean'])
    df['d49_ts']=df['d49_mean']*(df['ts_mean']/(global48+1e-9))
    df['d49_d48_ratio']=df['d49_mean']/(df['g_mean']+1e-9)
    df['jump_at_2']=df['geohash'].map(d49_at2)-df['geohash'].map(d48_at2)
    df['ratio_at_2']=df['geohash'].map(geo_ratio_at2)
    df['h0_jump']=df['h0']+df['jump_at_2'].fillna(df['d49_mean']-df['g_mean'])
    df['h0_ratio']=df['h0']*df['ratio_at_2'].fillna(df['d49_d48_ratio'])
    df['d49_anchor_trend']=df['r49_2_0']-df['r49_0_0']
    df['gap_from_2']=(df['ts_idx']-ts_to_idx['2:0']).clip(lower=0); df['gap_sq']=df['gap_from_2']**2
    df['d49_vel_extrap']=(df['geohash'].map(lambda g:t49_lu.get((g,'2:0'),np.nan))+df['d49_late_slope']*df['gap_from_2']).clip(lower=0)
    df['d49_geo_hour_pred']=df['d49_mean']*df['gh_rel'].fillna(1.0)
    df['d49_d49_hour_pred']=df['d49_mean']*df['d49gh_rel'].fillna(1.0)
    df['scale49_hour_pred']=df['base_scale']*df['gh_rel'].fillna(1.0)
    df['d49_ts_ratio_x_h0']=df['h0']*df['d49_ts_ratio'].fillna(1.0)

    ts_wf_d49=[ts_weather_demand.get(ts,{}).get(w,ts_global_demand.get(ts,global48)) for ts,w in zip(df['timestamp'],df['Weather'])]
    ts_wf_d48=[ts_weather_demand.get(ts,{}).get(w,ts_global_demand.get(ts,global48)) for ts,w in zip(df['timestamp'],df['d48_weather_at_ts'])]
    ts_gm=[ts_global_demand.get(ts,global48) for ts in df['timestamp']]
    df['ts_weather_ratio']=np.array(ts_wf_d49)/(np.array(ts_wf_d48)+1e-9)
    df['ts_temp_slope_col']=df['timestamp'].map(ts_temp_slope).fillna(0.0)
    df['ts_temp_ratio']=(1+df['ts_temp_slope_col']*df['temp_change_d48_to_d49'].fillna(0)).clip(0.1,5)
    df['condition_pred']=(df['h0']*df['scale49']*df['ts_weather_ratio'].clip(0.1,5)*df['ts_temp_ratio']).clip(0,1)

    df['d49_anchor_wea']=df['geohash'].map(d49_anchor_wea)
    df['test_w_demand']=df['Weather'].map(w_global).fillna(global49)
    df['anchor_w_demand']=df['d49_anchor_wea'].map(w_global).fillna(global49)
    df['weather_trans_ratio']=df['test_w_demand']/(df['anchor_w_demand']+1e-9)
    df['base_scale_weather']=df['base_scale']*df['weather_trans_ratio']
    df['temp_change_from_anchor']=df['temp_fill']-df['d49_anchor_temp'].fillna(df['temp_geo_mean'])

    for p in [3,4,5,6]:
        df=(df.merge(ps[p],on=f'p{p}',how='left').merge(ps[f'{p}ts'],on=[f'p{p}','timestamp'],how='left')
              .merge(ps[f'd49p{p}'].reset_index(),on=f'p{p}',how='left'))

    df['nbr_gm']=df['geohash'].map(gnbr_gm)
    nm48,nx48=nbr_ts_lookup(df['geohash'].tolist(),df['timestamp'].tolist())
    df['nbr_tm']=nm48; df['nbr_tx']=nx48; df['nbr_d49_geo']=df['geohash'].map(gnbr_d49); df['nbr_base']=np.array(nm48)*df['scale49']
    hf=df['h0'].fillna(df['h0_ratio']).fillna(df['d49_ts']).fillna(df['g_mean'])
    df['gi']=df['g_mean']*df['ts_mean']; df['hi']=hf*df['ts_mean']
    df['h0lvl_hi']=df['h0_lvl'].fillna(df['d49_ts'])*df['ts_mean']
    df['nbr_d49_ts_pred']=df['nbr_d49_geo']*(df['ts_mean']/(global48+1e-9))
    df['d49_geo_hour_nbr']=df['nbr_d49_geo']*df['gh_rel'].fillna(1.0)
    df['scale49_x_gap']=df['scale49']*df['gap_from_2']; df['d49_slope_x_gap']=df['d49_slope']*df['gap_from_2']
    df['d49_late_x_gap']=df['d49_late_slope']*df['gap_from_2']; df['h0_x_scale']=df['h0']*df['scale49']
    df['d49_mean_x_ts']=df['d49_mean']*df['ts_mean']
    df['temp_change_x_scale']=df['temp_change_d48_to_d49']*df['scale49']
    df['temp_change_x_h0']=df['temp_change_d48_to_d49']*df['h0']
    df['ts_weather_ratio_x_h0']=df['ts_weather_ratio']*df['h0']
    return df

print("Featurizing...")
tr_fe=featurize(train); te_fe=featurize(test)

cats=['geohash','RoadType','Weather','p3','p4','p5','p6','d49_anchor_wea','d48_weather_at_ts']
for c in cats:
    if c not in tr_fe.columns: continue
    le=LabelEncoder(); comb=pd.concat([tr_fe[c].fillna('_'),te_fe[c].fillna('_')]); le.fit(comb)
    tr_fe[c+'e']=le.transform(tr_fe[c].fillna('_')); te_fe[c+'e']=le.transform(te_fe[c].fillna('_'))

fcols=[
    'hour','minute','tod','ts_idx','hsin','hcos','tsin','tcos','msin','mcos','lat','lon',
    'hour_block','NumberofLanes','lv','lm',
    'Temperature','temp_delta','temp_x_ts','temp_x_hour',
    'd48_temp_at_ts','temp_change_d48_to_d49','weather_enc_d48','weather_enc_d49',
    'w_factor_d48','w_factor_d49','w_factor_ratio','h0_weather_adj',
    'ts_weather_ratio','ts_temp_slope_col','ts_temp_ratio',
    'temp_change_from_anchor','weather_trans_ratio','test_w_demand','anchor_w_demand',
    'base_scale_weather','condition_pred',
    'g_mean','g_std','g_median','g_max','g_min','g_skew',
    'ts_mean','ts_std','ts_med','w_mean','w_std','w_ts_mean','r_mean','r_std','r_h_mean',
    'gh_mean','gh_std','gh_med','gh_max','gh_rel','d49gh_rel',
    'h0','hl1','hl2','hl3','hl4','hl6','hl8','hl12','hl16','hl20','hl24',
    'hroll4','hroll8','hroll12','d48_peak','d48_morning','d48_afternoon','d48_ma_ratio','h0_vs_peak',
    'r49_2_0','r49_1_45','r49_1_30','r49_1_15','r49_1_0','r49_0_45','r49_0_30','r49_0_15','r49_0_0',
    'd49_mean','d49_std','d49_max','d49_min','d49_slope','d49_late_slope','d49_ts_ratio','d49_anchor_temp',
    'ols_a','ols_b','ols_r2_fit','ols_pred','nbr_ols_a','nbr_ols_b','nbr_ols_pred','blended_ols',
    'scale49','exp_scale_g','nbr_scale49','base_scale','base_exp','base_nbr','base_glob',
    'log_scale49','scale49_minus1',
    'h0_lvl','h0_add','h0_ratio','d49_ts','d49_d48_ratio','h0_jump','jump_at_2','ratio_at_2',
    'd49_anchor_trend','d49_vel_extrap','d49_geo_hour_pred','d49_d49_hour_pred',
    'scale49_hour_pred','d49_ts_ratio_x_h0',
    'p3_m','p4_m','p5_m','p6_m','p3_ts','p4_ts','p5_ts','p6_ts',
    'd49p3_m','d49p4_m','d49p5_m','d49p6_m',
    'nbr_gm','nbr_tm','nbr_tx','nbr_d49_geo','nbr_base','gap_from_2','gap_sq',
    'gi','hi','h0lvl_hi','nbr_d49_ts_pred','d49_geo_hour_nbr',
    'scale49_x_gap','d49_slope_x_gap','d49_late_x_gap','h0_x_scale','d49_mean_x_ts',
    'temp_change_x_scale','temp_change_x_h0','ts_weather_ratio_x_h0',
    'geohashe','RoadTypee','Weathere','p3e','p4e','p5e','p6e','d49_anchor_weae','d48_weather_at_tse',
]
fcols=[f for f in fcols if f in tr_fe.columns and f in te_fe.columns]
print(f"Features: {len(fcols)}")

X_all=tr_fe[fcols].astype(float).fillna(-1); y_all=train['demand'].values
yl_all=np.log1p(y_all); ys_all=np.sqrt(y_all)  # sqrt target for diversity
Xt=te_fe[fcols].astype(float).fillna(-1)

val_mask=(train['day']==48)&(train['ts_idx']>=ts_to_idx['2:15']); tr_mask=~val_mask
X_tr,X_va=X_all[tr_mask],X_all[val_mask]; y_tr,y_va=yl_all[tr_mask],yl_all[val_mask]
ys_tr=ys_all[tr_mask]; ys_va=ys_all[val_mask]
yreal_va=y_all[val_mask]; w_all=np.where(train['day'].values==49,5.0,1.0); w_tr=w_all[tr_mask]
print(f"Train: {tr_mask.sum()}, Val: {val_mask.sum()}")

SEEDS=[42,99,2024,7,314,1337,888]  # 7 seeds

# ===== LightGBM log1p target =====
lgb_p=dict(n_estimators=8000,learning_rate=0.01,num_leaves=511,min_child_samples=12,
    subsample=0.8,subsample_freq=1,colsample_bytree=0.6,reg_alpha=0.04,reg_lambda=0.25,n_jobs=-1,verbose=-1)
val_lgb,test_lgb=[],[]
for seed in SEEDS:
    print(f"[LGB seed={seed}]")
    m=LGBMRegressor(random_state=seed,**lgb_p)
    m.fit(X_tr,y_tr,sample_weight=w_tr,eval_set=[(X_va,y_va)],callbacks=[early_stopping(200,verbose=False),log_evaluation(0)])
    val_lgb.append(np.expm1(m.predict(X_va)))
    mf=LGBMRegressor(random_state=seed,**{**lgb_p,'n_estimators':int(m.best_iteration_*1.1)})
    mf.fit(X_all,yl_all,sample_weight=w_all)
    test_lgb.append(np.clip(np.expm1(mf.predict(Xt)),0,1))

# ===== LightGBM sqrt target (diversity) =====
lgb_p2=dict(n_estimators=6000,learning_rate=0.012,num_leaves=255,min_child_samples=15,
    subsample=0.8,subsample_freq=1,colsample_bytree=0.7,reg_alpha=0.05,reg_lambda=0.3,n_jobs=-1,verbose=-1)
val_lgb2,test_lgb2=[],[]
for seed in [42,2024,314]:
    print(f"[LGB-sqrt seed={seed}]")
    m=LGBMRegressor(random_state=seed,**lgb_p2)
    m.fit(X_tr,ys_tr,sample_weight=w_tr,eval_set=[(X_va,ys_va)],callbacks=[early_stopping(150,verbose=False),log_evaluation(0)])
    val_lgb2.append(m.predict(X_va)**2)
    mf=LGBMRegressor(random_state=seed,**{**lgb_p2,'n_estimators':int(m.best_iteration_*1.1)})
    mf.fit(X_all,ys_all,sample_weight=w_all)
    test_lgb2.append(np.clip(mf.predict(Xt)**2,0,1))

# ===== XGBoost =====
val_xgb,test_xgb=[],[]
if HAS_XGB:
    xgb_p=dict(n_estimators=6000,learning_rate=0.015,max_depth=9,min_child_weight=3,
        subsample=0.8,colsample_bytree=0.6,reg_alpha=0.04,reg_lambda=0.4,
        tree_method='hist',n_jobs=-1,verbosity=0,early_stopping_rounds=200)
    for seed in SEEDS[:5]:
        print(f"[XGB seed={seed}]")
        m=XGBRegressor(random_state=seed,**xgb_p)
        m.fit(X_tr,y_tr,sample_weight=w_tr,eval_set=[(X_va,y_va)],verbose=False)
        bi=m.best_iteration if hasattr(m,'best_iteration') and m.best_iteration else m.n_estimators
        val_xgb.append(np.expm1(m.predict(X_va)))
        fp={k:v for k,v in xgb_p.items() if k!='early_stopping_rounds'}
        mf=XGBRegressor(random_state=seed,**{**fp,'n_estimators':int(bi*1.1)+1})
        mf.fit(X_all,yl_all,sample_weight=w_all,verbose=False)
        test_xgb.append(np.clip(np.expm1(mf.predict(Xt)),0,1))

# ===== CatBoost =====
cb_p=dict(iterations=5000,learning_rate=0.025,depth=7,l2_leaf_reg=5,subsample=0.8,
    colsample_bylevel=0.7,min_data_in_leaf=20,random_strength=1,
    loss_function='RMSE',eval_metric='RMSE',verbose=0,thread_count=-1)
val_cb,test_cb=[],[]
for seed in SEEDS[:5]:
    print(f"[CB seed={seed}]")
    m=CatBoostRegressor(random_seed=seed,early_stopping_rounds=200,**cb_p)
    m.fit(X_tr.values,y_tr,sample_weight=w_tr,eval_set=(X_va.values,y_va))
    val_cb.append(np.expm1(m.predict(X_va.values)))
    mf=CatBoostRegressor(random_seed=seed,**{**cb_p,'iterations':int(m.best_iteration_*1.1)+1})
    mf.fit(X_all.values,yl_all,sample_weight=w_all)
    test_cb.append(np.clip(np.expm1(mf.predict(Xt.values)),0,1))

# ===== ExtraTrees =====
print("[ExtraTrees]")
et=ExtraTreesRegressor(n_estimators=800,max_features=0.5,min_samples_leaf=8,n_jobs=-1,random_state=42)
et.fit(X_tr,y_tr,sample_weight=w_tr)
val_et=np.clip(np.expm1(et.predict(X_va)),0,1)
et_full=ExtraTreesRegressor(n_estimators=800,max_features=0.5,min_samples_leaf=8,n_jobs=-1,random_state=42)
et_full.fit(X_all,yl_all,sample_weight=w_all)
test_et=np.clip(np.expm1(et_full.predict(Xt)),0,1)

# ===== RandomForest =====
print("[RandomForest]")
rf=RandomForestRegressor(n_estimators=400,max_features=0.4,min_samples_leaf=10,n_jobs=-1,random_state=42)
rf.fit(X_tr,y_tr,sample_weight=w_tr)
val_rf=np.clip(np.expm1(rf.predict(X_va)),0,1)
rf_full=RandomForestRegressor(n_estimators=400,max_features=0.4,min_samples_leaf=10,n_jobs=-1,random_state=42)
rf_full.fit(X_all,yl_all,sample_weight=w_all)
test_rf=np.clip(np.expm1(rf_full.predict(Xt)),0,1)

# ===== Assemble & Ridge stack =====
val_base=np.clip(X_va['base_scale'].values,0,1)
val_base=np.where(np.isnan(val_base)|(val_base<0),X_va['base_glob'].values,val_base)
val_base=np.clip(np.nan_to_num(val_base,nan=global49),0,1)

components={
    'lgb':   np.clip(np.mean(val_lgb,  axis=0),0,1),
    'lgb2':  np.clip(np.mean(val_lgb2, axis=0),0,1),
    'cb':    np.clip(np.mean(val_cb,   axis=0),0,1),
    'et':    val_et, 'rf': val_rf,
    'cond':  np.clip(X_va['condition_pred'].values,0,1),
    'ols':   np.clip(X_va['blended_ols'].values,0,1),
    'base':  val_base,
}
if HAS_XGB and val_xgb: components['xgb']=np.clip(np.mean(val_xgb,axis=0),0,1)

for k,v in sorted(components.items()): print(f"  {k:8s} R2={r2_score(yreal_va,v):.5f}")

# Ridge stacking
keys=list(components.keys())
val_stack=np.column_stack([components[k] for k in keys])

# Use non-negative Ridge to avoid negative weights
from sklearn.linear_model import Ridge
ridge=Ridge(alpha=10.0,fit_intercept=False,positive=True)
ridge.fit(val_stack,yreal_va)
# Normalize weights
w_ridge=np.maximum(ridge.coef_,0); w_ridge/=(w_ridge.sum()+1e-9)
val_blend=np.clip((val_stack*w_ridge).sum(axis=1),0,1)
print(f"\nRidge blend R2={r2_score(yreal_va,val_blend):.5f}")
for k,w in zip(keys,w_ridge): print(f"  {k}: {w:.4f}")

# Also grid search for comparison
best_r2,best_gw=-1e9,w_ridge.copy()
np.random.seed(0)
for _ in range(100000):
    w=np.random.dirichlet(np.ones(len(keys)))
    pred=(val_stack*w).sum(axis=1)
    r=r2_score(yreal_va,np.clip(pred,0,1))
    if r>best_r2: best_r2,best_gw=r,w

print(f"Grid search blend R2={best_r2:.5f}")

# Use whichever is better
final_w = best_gw if best_r2 > r2_score(yreal_va,val_blend) else w_ridge
final_r2 = max(best_r2, r2_score(yreal_va,val_blend))
print(f"Final blend R2={final_r2:.5f}")

# ===== Test prediction =====
test_base_v=Xt['base_scale'].values
test_base_v=np.where(np.isnan(test_base_v)|(test_base_v<0),Xt['base_glob'].values,test_base_v)
test_base_v=np.clip(np.nan_to_num(test_base_v,nan=global49),0,1)

test_components={
    'lgb':   np.clip(np.mean(test_lgb,  axis=0),0,1),
    'lgb2':  np.clip(np.mean(test_lgb2, axis=0),0,1),
    'cb':    np.clip(np.mean(test_cb,   axis=0),0,1),
    'et':    test_et,'rf':test_rf,
    'cond':  np.clip(Xt['condition_pred'].values,0,1),
    'ols':   np.clip(Xt['blended_ols'].values,0,1),
    'base':  test_base_v,
}
if HAS_XGB and test_xgb: test_components['xgb']=np.clip(np.mean(test_xgb,axis=0),0,1)

test_stack=np.column_stack([test_components[k] for k in keys])
preds=np.clip((test_stack*final_w).sum(axis=1),0,1)

sub=pd.DataFrame({'Index':test['Index'],'demand':preds})
out='submission_final.csv'
sub.to_csv(out,index=False)
print(f"\nSaved {out}  shape={sub.shape}")
print(sub.head())
print(f"Expected score ~ {100*final_r2:.2f}")
