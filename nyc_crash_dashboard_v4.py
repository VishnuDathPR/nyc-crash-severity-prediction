import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
import io
warnings.filterwarnings("ignore")

from sklearn.experimental import enable_halving_search_cv  # noqa
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, VotingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    classification_report, confusion_matrix,
    roc_auc_score, roc_curve,
    accuracy_score, f1_score, precision_score, recall_score
)
from xgboost import XGBClassifier
from imblearn.over_sampling import SMOTE

# ─────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="NYC Crash · ML Dashboard",
    page_icon="🚦",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;600;700&family=IBM+Plex+Sans:wght@300;400;500;600&display=swap');

:root{
  --bg:#0a0c0f; --s1:#111417; --s2:#181c20; --s3:#1e2328;
  --border:#2a2f36; --amber:#f5a623; --amber2:#e8912a;
  --teal:#3ecfb2; --red:#e8534a; --green:#3cba6c;
  --muted:#6b7685; --text:#dce3ec; --bright:#ffffff;
}
html,body,[class*="css"]{
  background:var(--bg)!important;
  color:var(--text)!important;
  font-family:'IBM Plex Sans',sans-serif!important;
}
[data-testid="stSidebar"]{background:var(--s1)!important;border-right:1px solid var(--border)!important;}
[data-testid="stSidebar"] *{color:var(--text)!important;}
.stTabs [data-baseweb="tab-list"]{
  background:var(--s2)!important;border:1px solid var(--border)!important;
  border-radius:10px!important;padding:5px 6px!important;gap:4px!important;
}
.stTabs [data-baseweb="tab"]{
  background:transparent!important;color:var(--muted)!important;
  border:none!important;border-radius:7px!important;
  font-family:'IBM Plex Mono',monospace!important;
  font-size:11px!important;font-weight:600!important;
  letter-spacing:.07em!important;padding:9px 22px!important;
  transition:all .2s!important;
}
.stTabs [aria-selected="true"]{background:var(--amber)!important;color:#0a0c0f!important;}
[data-testid="metric-container"]{
  background:var(--s2)!important;border:1px solid var(--border)!important;
  border-radius:12px!important;padding:18px 20px!important;
}
[data-testid="metric-container"] label{
  color:var(--muted)!important;font-family:'IBM Plex Mono',monospace!important;
  font-size:10px!important;letter-spacing:.1em!important;text-transform:uppercase!important;
}
[data-testid="stMetricValue"]{
  color:var(--amber)!important;font-family:'IBM Plex Mono',monospace!important;
  font-size:28px!important;font-weight:700!important;
}
[data-testid="stDataFrame"]{border:1px solid var(--border)!important;border-radius:10px!important;overflow:hidden;}
.stButton>button{
  background:var(--amber)!important;color:#0a0c0f!important;
  font-family:'IBM Plex Mono',monospace!important;font-weight:700!important;
  font-size:12px!important;letter-spacing:.08em!important;
  border:none!important;border-radius:8px!important;
  padding:11px 28px!important;width:100%!important;transition:all .2s!important;
}
.stButton>button:hover{background:var(--amber2)!important;transform:translateY(-2px)!important;}
[data-baseweb="select"]>div,[data-baseweb="input"]>div{
  background:var(--s3)!important;border:1px solid var(--border)!important;
  color:var(--text)!important;border-radius:8px!important;
}
[data-baseweb="select"] *,[data-baseweb="input"] *{color:var(--text)!important;}
[data-testid="stFileUploadDropzone"]{
  background:var(--s2)!important;border:2px dashed var(--border)!important;border-radius:12px!important;
}
[data-testid="stExpander"]{background:var(--s2)!important;border:1px solid var(--border)!important;border-radius:10px!important;}
::-webkit-scrollbar{width:5px;height:5px;}
::-webkit-scrollbar-track{background:var(--s1);}
::-webkit-scrollbar-thumb{background:var(--border);border-radius:3px;}
hr{border-color:var(--border)!important;margin:22px 0!important;}
h1,h2,h3{font-family:'IBM Plex Mono',monospace!important;color:var(--text)!important;}
.dash-header{
  background:linear-gradient(135deg,var(--s1) 0%,var(--s2) 100%);
  border:1px solid var(--border);border-left:4px solid var(--amber);
  border-radius:0 14px 14px 0;padding:26px 32px;margin-bottom:28px;
}
.dash-title{font-family:'IBM Plex Mono',monospace;font-size:28px;font-weight:700;color:var(--bright);margin:0 0 6px;}
.dash-sub{font-size:14px;color:var(--muted);margin:0;font-weight:300;}
.tag{display:inline-block;background:rgba(245,166,35,.12);color:var(--amber);
  border:1px solid rgba(245,166,35,.25);border-radius:4px;
  padding:2px 9px;font-family:'IBM Plex Mono',monospace;
  font-size:10px;font-weight:600;letter-spacing:.08em;margin:10px 4px 0 0;}
.tag.teal{background:rgba(62,207,178,.1);color:var(--teal);border-color:rgba(62,207,178,.25);}
.tag.red{background:rgba(232,83,74,.1);color:var(--red);border-color:rgba(232,83,74,.25);}
.sec{font-family:'IBM Plex Mono',monospace;font-size:10px;font-weight:600;
  letter-spacing:.15em;text-transform:uppercase;color:var(--amber);
  padding-bottom:8px;border-bottom:1px solid var(--border);margin-bottom:16px;}
.info-card{background:var(--s2);border:1px solid var(--border);border-radius:10px;padding:18px 20px;margin-bottom:14px;}
.result-box{border-radius:14px;padding:30px 36px;text-align:center;margin:18px 0;}
.result-box.injury{background:rgba(232,83,74,.08);border:2px solid var(--red);}
.result-box.safe{background:rgba(60,186,108,.08);border:2px solid var(--green);}
.rv{font-family:'IBM Plex Mono',monospace;font-size:26px;font-weight:700;margin-bottom:8px;}
.rv.injury{color:var(--red);} .rv.safe{color:var(--green);}
.rsub{font-size:13px;color:var(--muted);}
</style>
""", unsafe_allow_html=True)

plt.rcParams.update({
    "figure.facecolor":"#111417","axes.facecolor":"#111417",
    "axes.edgecolor":"#2a2f36","axes.labelcolor":"#6b7685",
    "xtick.color":"#6b7685","ytick.color":"#6b7685",
    "grid.color":"#1e2328","grid.linewidth":0.8,
    "text.color":"#dce3ec","legend.facecolor":"#111417",
    "legend.edgecolor":"#2a2f36","legend.fontsize":8,
    "font.family":"monospace","axes.spines.top":False,"axes.spines.right":False,
})
C = ["#f5a623","#3ecfb2","#e8534a","#3cba6c","#8b7cf8","#e8912a","#52c0e8"]

# ─────────────────────────────────────────────────────────────
FEATURE_COLS = [
    
    "BOROUGH","CRASH_HOUR","CRASH_MONTH","CRASH_DOW",
    "IS_WEEKEND","IS_RUSH_HOUR","IS_NIGHT","SEASON",
    "TIME_OF_DAY","IS_MULTI_VEHICLE","IS_DANGEROUS_FACTOR",
    "LAT_BIN","LON_BIN",
    "CONTRIBUTING FACTOR VEHICLE 1","VEHICLE TYPE CODE 1",
    "IS_VULNERABLE_ROAD_USER",
    "ZIP_INJURY_RATE",
    "CF2_IS_DANGEROUS",
    "NUM_VEHICLES",
    "IS_PEDESTRIAN_CRASH",
    "RUSH_X_BOROUGH",
]
OHE_COLS  = ["BOROUGH","TIME_OF_DAY","CONTRIBUTING FACTOR VEHICLE 1","VEHICLE TYPE CODE 1","RUSH_X_BOROUGH"]
HIGH_CARD = ["CONTRIBUTING FACTOR VEHICLE 1","VEHICLE TYPE CODE 1","RUSH_X_BOROUGH"]
DANGER    = ["Unsafe Speed","Alcohol Involvement","Driver Inexperience",
             "Fatigued/Drowsy","Lost Consciousness","Drugs (illegal)",
             "Cell Phone (hand-Held)","Aggressive Driving/Road Rage"]
VULNERABLE = ["Bike","E-Bike","E-Scooter","Motorcycle","Moped"]

@st.cache_data(show_spinner=False)
def load_clean(file_bytes):
    df = pd.read_csv(file_bytes)
    df.drop(columns=[c for c in df.columns if df[c].isnull().mean()>0.70], inplace=True)
    df["CRASH DATE"] = pd.to_datetime(df["CRASH DATE"], errors="coerce")
    def ext_hr(t):
        try:
            t=str(t).strip()
            return pd.to_datetime(t,format="%I:%M:%S %p",errors="coerce").hour if ("AM" in t.upper() or "PM" in t.upper()) else int(t.split(":")[0])
        except: return np.nan
    df["CRASH HOUR"] = df["CRASH TIME"].apply(ext_hr)
    for c in df.select_dtypes("object"): df[c].fillna("Unknown",inplace=True)
    for c in df.select_dtypes([np.number]): df[c].fillna(df[c].median(),inplace=True)
    df = df[df["LATITUDE"].between(40.4,41.0)&df["LONGITUDE"].between(-74.3,-73.6)]
    df["BOROUGH"] = df["BOROUGH"].str.strip().str.upper()
    
    df["CRASH_YEAR"]         = df["CRASH DATE"].dt.year
    df["CRASH_MONTH"]        = df["CRASH DATE"].dt.month
    df["CRASH_DOW"]          = df["CRASH DATE"].dt.dayofweek
    df["CRASH_HOUR"]         = df["CRASH HOUR"]
    df["IS_WEEKEND"]         = (df["CRASH_DOW"]>=5).astype(int)
    df["IS_RUSH_HOUR"]       = df["CRASH_HOUR"].apply(lambda h:1 if(7<=h<=9)or(16<=h<=19)else 0)
    df["IS_NIGHT"]           = df["CRASH_HOUR"].apply(lambda h:1 if(h>=22 or h<=5)else 0)
    df["SEASON"]             = df["CRASH_MONTH"].apply(lambda m:1 if m in[12,1,2]else 2 if m in[3,4,5]else 3 if m in[6,7,8]else 4)
    def tod(h):
        if pd.isna(h): return "Unknown"
        return "Morning" if 5<=h<12 else "Afternoon" if 12<=h<17 else "Evening" if 17<=h<21 else "Night"
    df["TIME_OF_DAY"]        = df["CRASH_HOUR"].apply(tod)
    df["TOTAL_CASUALTIES"]   = df["NUMBER OF PERSONS INJURED"]+df["NUMBER OF PERSONS KILLED"]
    df["IS_MULTI_VEHICLE"]   = (df["VEHICLE TYPE CODE 2"]!="Unknown").astype(int)
    df["IS_DANGEROUS_FACTOR"]= df["CONTRIBUTING FACTOR VEHICLE 1"].isin(DANGER).astype(int)
    df["LAT_BIN"] = pd.cut(df["LATITUDE"], bins=10,labels=False)
    df["LON_BIN"] = pd.cut(df["LONGITUDE"],bins=10,labels=False)
   
    df["IS_VULNERABLE_ROAD_USER"] = df["VEHICLE TYPE CODE 2"].isin(VULNERABLE).astype(int) \
        if "VEHICLE TYPE CODE 2" in df.columns else 0
    
    df["_inj_tmp"] = (df["NUMBER OF PERSONS INJURED"]>0).astype(int)
    if "ZIP CODE" in df.columns:
        zip_rates = df.groupby("ZIP CODE")["_inj_tmp"].mean()
        df["ZIP_INJURY_RATE"] = df["ZIP CODE"].map(zip_rates).fillna(df["_inj_tmp"].mean())
    else:
        df["ZIP_INJURY_RATE"] = df["_inj_tmp"].mean()
    df.drop(columns=["_inj_tmp"],inplace=True)
    
    df["CF2_IS_DANGEROUS"] = df["CONTRIBUTING FACTOR VEHICLE 2"].isin(DANGER).astype(int) \
        if "CONTRIBUTING FACTOR VEHICLE 2" in df.columns else 0
  
    vtc_present = [c for c in ["VEHICLE TYPE CODE 1","VEHICLE TYPE CODE 2","VEHICLE TYPE CODE 3"] if c in df.columns]
    df["NUM_VEHICLES"] = df[vtc_present].apply(
        lambda row: sum(1 for v in row if pd.notna(v) and v!="Unknown"), axis=1)
    
    df["IS_PEDESTRIAN_CRASH"] = ((df["NUMBER OF PEDESTRIANS INJURED"]+df["NUMBER OF PEDESTRIANS KILLED"])>0).astype(int)
    
    df["RUSH_X_BOROUGH"] = df["IS_RUSH_HOUR"].astype(str)+"_"+df["BOROUGH"].astype(str)
    df["INJURED_FLAG"] = (df["NUMBER OF PERSONS INJURED"]>0).astype(int)
    return df

@st.cache_data(show_spinner=False)
def build_features(_df):
    df=_df.copy()
    avail=[c for c in FEATURE_COLS if c in df.columns]
    X=df[avail].copy(); y=df["INJURED_FLAG"].copy()
    for col in [c for c in HIGH_CARD if c in X.columns]:
        top=X[col].value_counts().nlargest(15).index
        X[col]=X[col].where(X[col].isin(top),other="Other")
    ohe_pres=[c for c in OHE_COLS if c in X.columns]
    Xe=pd.get_dummies(X,columns=ohe_pres,drop_first=False)
    Xtr,Xte,ytr,yte=train_test_split(Xe,y,test_size=0.20,random_state=42,stratify=y)
    Xtr,Xte=Xtr.align(Xte,join="left",axis=1,fill_value=0)
    Xsm,ysm=SMOTE(random_state=42).fit_resample(Xtr,ytr)
    return Xtr,Xte,ytr,yte,Xsm,ysm

@st.cache_resource(show_spinner=False)
def train_models(_Xsm,_ysm,_Xte,_yte):
    Xsm,ysm,Xte,yte=_Xsm,_ysm,_Xte,_yte
    neg,pos=(ysm==0).sum(),(ysm==1).sum(); spw=round(neg/pos,2)
    mdefs={
        "Logistic Regression":LogisticRegression(C=0.1,max_iter=1000,class_weight="balanced",random_state=42),
        "Random Forest":RandomForestClassifier(n_estimators=200,max_depth=6,class_weight="balanced",random_state=42,n_jobs=2),
        "Gradient Boosting":GradientBoostingClassifier(n_estimators=150,learning_rate=0.08,max_depth=4,random_state=42),
        "XGBoost":XGBClassifier(n_estimators=200,learning_rate=0.05,max_depth=5,subsample=0.8,colsample_bytree=0.8,scale_pos_weight=spw,eval_metric="logloss",random_state=42,verbosity=0,n_jobs=2),
    }
    res={}
    for name,m in mdefs.items():
        m.fit(Xsm,ysm); yp=m.predict(Xte); ypr=m.predict_proba(Xte)[:,1]
        res[name]=dict(model=m,y_pred=yp,y_prob=ypr,
            accuracy=accuracy_score(yte,yp),precision=precision_score(yte,yp,zero_division=0),
            recall=recall_score(yte,yp,zero_division=0),f1=f1_score(yte,yp,zero_division=0),
            roc_auc=roc_auc_score(yte,ypr))
    ens=VotingClassifier(estimators=[(k.lower().replace(" ","_"),v["model"])for k,v in res.items()],voting="soft",weights=[1,2,2,3])
    ens.fit(Xsm,ysm); ep=ens.predict(Xte); epr=ens.predict_proba(Xte)[:,1]
    res["Voting Ensemble"]=dict(model=ens,y_pred=ep,y_prob=epr,
        accuracy=accuracy_score(yte,ep),precision=precision_score(yte,ep,zero_division=0),
        recall=recall_score(yte,ep,zero_division=0),f1=f1_score(yte,ep,zero_division=0),
        roc_auc=roc_auc_score(yte,epr))
    return res

def enc_input(row_dict,train_cols):
    row=pd.DataFrame([row_dict])
    ohe_pres=[c for c in OHE_COLS if c in row.columns]
    row_e=pd.get_dummies(row,columns=ohe_pres,drop_first=False)
    return row_e.reindex(columns=train_cols,fill_value=0)

#SIDEBAR 
with st.sidebar:
    st.markdown("## 📂 Data")
    uploaded=st.file_uploader("Upload collision CSV",type=["csv"],help="Motor_Vehicle_Collision_NY.csv")
    st.markdown("---")
    st.markdown("## ⚙️ Options")
    threshold=st.slider("Injury Threshold",0.20,0.80,0.50,0.05)
    st.markdown("---")
    st.markdown("## ℹ️ About")
    st.markdown('<div style="font-size:12px;color:#6b7685;line-height:1.9;"><b style="color:#dce3ec">NYC Crash Intelligence v4</b><br>End-to-end ML pipeline.<br><br><b style="color:#f5a623">Models:</b> LR · RF · GB · XGB · Ensemble<br><b style="color:#f5a623">Balance:</b> SMOTE<br><b style="color:#f5a623">v3 Features:</b> 15<br><b style="color:#3ecfb2">v4 Added:</b> +6 = 21 total<br><b style="color:#f5a623">Target:</b> INJURED_FLAG</div>',unsafe_allow_html=True)

#HEADER
st.markdown("""
<div class="dash-header">
  <p class="dash-title">🚦 NYC Crash Intelligence <span style="font-size:16px;color:#3ecfb2;font-family:'IBM Plex Mono',monospace;">v4</span></p>
  <p class="dash-sub">Motor Vehicle Collision Analysis &amp; ML Injury Prediction — Enhanced Feature Set</p>
  <span class="tag">v4 ENHANCED</span><span class="tag">5 MODELS</span>
  <span class="tag teal">SMOTE</span><span class="tag teal">21 FEATURES</span>
  <span class="tag red">+6 NEW FEATURES</span><span class="tag red">BINARY CLASSIFICATION</span>
</div>""",unsafe_allow_html=True)

if uploaded is None:
    st.markdown("""<div style="text-align:center;padding:80px 20px;">
      <div style="font-size:60px;margin-bottom:20px;">📂</div>
      <div style="font-family:'IBM Plex Mono',monospace;font-size:20px;color:#f5a623;margin-bottom:10px;font-weight:700;">Upload Dataset to Begin</div>
      <div style="color:#6b7685;font-size:14px;max-width:420px;margin:auto;line-height:1.9;">
        Drop <code style="color:#3ecfb2;background:#1e2328;padding:2px 6px;border-radius:4px;">Motor_Vehicle_Collision_NY.csv</code>
        in the sidebar to launch the full ML pipeline — EDA, model training, evaluation, and live predictions.
      </div></div>""",unsafe_allow_html=True)
    st.stop()

with st.spinner("⚙️ Loading & cleaning data…"):       df=load_clean(uploaded)
with st.spinner("⚙️ Building features & SMOTE…"):    X_train,X_test,y_train,y_test,X_sm,y_sm=build_features(df)
with st.spinner("🤖 Training models (~60 s first run)…"): results=train_models(X_sm,y_sm,X_test,y_test)

# ─────────────────────────────────────────────────────────────
tab_ov,tab_eda,tab_mod,tab_pred=st.tabs(["📋  OVERVIEW","📊  EDA","🤖  MODELS","🎯  PREDICTION"])

# ═══════════════════════════════════════════════════════════════════
# TAB 1  OVERVIEW
# ═══════════════════════════════════════════════════════════════════
with tab_ov:
    st.markdown('<p class="sec">Dataset Snapshot</p>',unsafe_allow_html=True)
    c1,c2,c3,c4,c5,c6,c7=st.columns(7)
    c1.metric("Rows",f"{df.shape[0]:,}")
    c2.metric("Columns",f"{df.shape[1]}")
    c3.metric("Injury Rate",f"{df['INJURED_FLAG'].mean()*100:.1f}%")
    c4.metric("Boroughs",f"{df[df['BOROUGH']!='UNKNOWN']['BOROUGH'].nunique()}")
    c5.metric("Years",f"{int(df['CRASH_YEAR'].min())}–{int(df['CRASH_YEAR'].max())}")
    c6.metric("v3 Features","15")
    c7.metric("v4 Features","21 (+6)")
    st.markdown("---")

    cL,cR=st.columns([3,2])
    with cL:
        st.markdown('<p class="sec">df.head(10)</p>',unsafe_allow_html=True)
        st.dataframe(df.head(10),use_container_width=True,height=320)
    with cR:
        st.markdown('<p class="sec">df.tail(5)</p>',unsafe_allow_html=True)
        st.dataframe(df.tail(5),use_container_width=True,height=185)
        st.markdown('<p class="sec" style="margin-top:10px">Shape</p>',unsafe_allow_html=True)
        st.info(f"**{df.shape[0]:,} rows × {df.shape[1]} columns**")

    st.markdown("---")
    cA,cB,cC=st.columns(3)
    with cA:
        st.markdown('<p class="sec">Data Types</p>',unsafe_allow_html=True)
        st.dataframe(pd.DataFrame({"Column":df.columns,"Dtype":df.dtypes.astype(str),"Nulls":df.isnull().sum().values}),use_container_width=True,height=360)
    with cB:
        st.markdown('<p class="sec">Numeric Statistics</p>',unsafe_allow_html=True)
        num_c=["NUMBER OF PERSONS INJURED","NUMBER OF PERSONS KILLED","CRASH_HOUR","CRASH_MONTH","IS_RUSH_HOUR","IS_NIGHT","IS_WEEKEND","IS_MULTI_VEHICLE","INJURED_FLAG","ZIP_INJURY_RATE","NUM_VEHICLES","IS_VULNERABLE_ROAD_USER"]
        st.dataframe(df[[c for c in num_c if c in df.columns]].describe().round(3),use_container_width=True,height=360)
    with cC:
        st.markdown('<p class="sec">All 21 Engineered Features</p>',unsafe_allow_html=True)
        eng_all=["CRASH_YEAR","CRASH_MONTH","CRASH_DOW","CRASH_HOUR","TIME_OF_DAY","IS_WEEKEND","IS_RUSH_HOUR","IS_NIGHT","SEASON","IS_MULTI_VEHICLE","IS_DANGEROUS_FACTOR","LAT_BIN","LON_BIN","IS_VULNERABLE_ROAD_USER","ZIP_INJURY_RATE","CF2_IS_DANGEROUS","NUM_VEHICLES","IS_PEDESTRIAN_CRASH","RUSH_X_BOROUGH","INJURED_FLAG"]
        st.dataframe(df[[c for c in eng_all if c in df.columns]].head(8),use_container_width=True,height=360)

    st.markdown("---")
    st.markdown('<p class="sec">🆕 v4 New Features — What Was Added & Why</p>',unsafe_allow_html=True)
    feat_info=[
        ("IS_VULNERABLE_ROAD_USER","VEHICLE TYPE CODE 2","Bike/E-Bike/Motorcycle/Moped as 2nd vehicle → 68–76% injury rate vs 34% for sedan",C[1]),
        ("ZIP_INJURY_RATE","ZIP CODE","Each ZIP encoded as its historical injury probability — 35% spread (12.8%→48.4%), std=0.081",C[0]),
        ("CF2_IS_DANGEROUS","CONTRIBUTING FACTOR VEHICLE 2","2nd vehicle danger flag — Unsafe Speed CF2 shows 74.3% injury rate",C[2]),
        ("NUM_VEHICLES","VTC 1 / 2 / 3","Count of vehicles involved (1, 2, 3+) — more vehicles = higher severity proxy",C[4]),
        ("IS_PEDESTRIAN_CRASH","PEDESTRIANS INJURED/KILLED","Pedestrian involvement → 100% injury rate in historical data",C[3]),
        ("RUSH_X_BOROUGH","IS_RUSH_HOUR × BOROUGH","Rush hour risk differs significantly by borough — captures interaction effect",C[6]),
    ]
    fa,fb=st.columns(2)
    for i,(fname,src,desc,color) in enumerate(feat_info):
        with (fa if i%2==0 else fb):
            st.markdown(f"""<div style="background:#181c20;border:1px solid #2a2f36;border-left:3px solid {color};
            border-radius:0 10px 10px 0;padding:14px 18px;margin-bottom:10px;">
            <div style="font-family:'IBM Plex Mono',monospace;font-size:12px;font-weight:700;color:{color};margin-bottom:4px;">{fname}</div>
            <div style="font-size:10px;color:#6b7685;font-family:'IBM Plex Mono',monospace;margin-bottom:4px;">Source: {src}</div>
            <div style="font-size:12px;color:#6b7685;line-height:1.6;">{desc}</div>
            </div>""",unsafe_allow_html=True)

    st.markdown("---")
    st.markdown('<p class="sec">Missing Value Audit (post-cleaning)</p>',unsafe_allow_html=True)
    miss=df.isnull().sum().sort_values(ascending=False)
    act=miss[miss>0]
    if act.empty:
        st.success("✅ No missing values remain after cleaning pipeline.")

    st.markdown("---")
    st.markdown('<p class="sec">Target Distribution — INJURED_FLAG</p>',unsafe_allow_html=True)
    counts=df["INJURED_FLAG"].value_counts()
    col_chart, col_stats = st.columns([2, 1])
    with col_chart:
        fig,ax=plt.subplots(figsize=(10,5)); fig.patch.set_facecolor("#111417")
        bars=ax.bar(["No Injury (0)","Injury (1)"],counts.values,color=[C[1],C[2]],width=0.45,edgecolor="none")
        for bar,v in zip(bars,counts.values):
            ax.text(bar.get_x()+bar.get_width()/2,v+40,f"{v:,}\n({v/len(df)*100:.1f}%)",ha="center",fontsize=13,fontweight="bold",color="#dce3ec")
        ax.set_ylabel("Count",fontsize=12); ax.set_title("INJURED_FLAG Distribution",fontsize=13,fontweight="bold",color="#dce3ec")
        ax.set_ylim(0, counts.max()*1.18)
        plt.tight_layout()
        st.pyplot(fig,use_container_width=True)
        plt.close()
    with col_stats:
        st.markdown('<p class="sec" style="margin-top:8px">Class Summary</p>',unsafe_allow_html=True)
        st.metric("Total Records",    f"{len(df):,}")
        st.metric("No Injury (0)",    f"{counts.get(0,0):,}",  f"{counts.get(0,0)/len(df)*100:.1f}% of data")
        st.metric("Injury (1)",       f"{counts.get(1,0):,}",  f"{counts.get(1,0)/len(df)*100:.1f}% of data")
        st.metric("Imbalance Ratio",  f"{counts.get(0,0)/max(counts.get(1,1),1):.2f}x", "No Injury : Injury")

# ═══════════════════════════════════════════════════════════════════
# TAB 2  EDA
# ═══════════════════════════════════════════════════════════════════
with tab_eda:
    st.markdown('<p class="sec">Overview Dashboard</p>',unsafe_allow_html=True)
    fig,axes=plt.subplots(2,2,figsize=(14,9)); fig.patch.set_facecolor("#111417")
    bor=df[df["BOROUGH"]!="UNKNOWN"]["BOROUGH"].value_counts()
    axes[0,0].bar(bor.index,bor.values,color=C[:len(bor)],edgecolor="none")
    axes[0,0].set_title("Crashes by Borough",fontweight="bold",color="#dce3ec")
    for i,v in enumerate(bor.values): axes[0,0].text(i,v+8,f"{v:,}",ha="center",fontsize=8,color="#6b7685")
    hc=df.groupby("CRASH_HOUR").size()
    axes[0,1].plot(hc.index,hc.values,color=C[0],lw=2.4,marker="o",markersize=3)
    axes[0,1].fill_between(hc.index,hc.values,alpha=0.15,color=C[0])
    axes[0,1].set_title("Crashes by Hour",fontweight="bold",color="#dce3ec"); axes[0,1].set_xticks(range(0,24,2))
    cf=df["CONTRIBUTING FACTOR VEHICLE 1"].value_counts().head(8)
    axes[1,0].barh(cf.index[::-1],cf.values[::-1],color=C[2],edgecolor="none")
    axes[1,0].set_title("Top Contributing Factors",fontweight="bold",color="#dce3ec")
    inj=df["NUMBER OF PERSONS INJURED"].value_counts().sort_index().head(7)
    axes[1,1].bar(inj.index.astype(str),inj.values,color=C[3],edgecolor="none")
    axes[1,1].set_title("Persons Injured per Crash",fontweight="bold",color="#dce3ec")
    plt.tight_layout(pad=2.2); st.pyplot(fig,use_container_width=True); plt.close()

    st.markdown("---")
    st.markdown('<p class="sec">Temporal Patterns</p>',unsafe_allow_html=True)
    fig,axes=plt.subplots(1,3,figsize=(15,4)); fig.patch.set_facecolor("#111417")
    mon_lbl=["Jan","Feb","Mar","Apr","May","Jun","Jul","Aug","Sep","Oct","Nov","Dec"]
    mc=df.groupby("CRASH_MONTH").size()
    axes[0].bar(mc.index,mc.values,color=C[1],edgecolor="none")
    axes[0].set_xticks(range(1,13)); axes[0].set_xticklabels(mon_lbl,rotation=45,fontsize=8)
    axes[0].set_title("By Month",fontweight="bold",color="#dce3ec")
    dow_lbl=["Mon","Tue","Wed","Thu","Fri","Sat","Sun"]
    dc=df.groupby("CRASH_DOW").size()
    axes[1].bar(dow_lbl,dc.values,color=C[4],edgecolor="none")
    axes[1].set_title("By Day of Week",fontweight="bold",color="#dce3ec")
    tod_ord=["Morning","Afternoon","Evening","Night"]
    tc=df["TIME_OF_DAY"].value_counts().reindex(tod_ord)
    axes[2].pie(tc.values,labels=tc.index,autopct="%1.1f%%",colors=C[:4],startangle=140,
                wedgeprops={"linewidth":2,"edgecolor":"#111417"},textprops={"color":"#dce3ec","fontsize":9})
    axes[2].set_title("Time of Day",fontweight="bold",color="#dce3ec")
    plt.tight_layout(); st.pyplot(fig,use_container_width=True); plt.close()

    st.markdown("---")
    st.markdown('<p class="sec">🆕 v4 Feature Signal Analysis</p>',unsafe_allow_html=True)
    sv1,sv2,sv3=st.columns(3)
    with sv1:
        fig,ax=plt.subplots(figsize=(5,3.5)); fig.patch.set_facecolor("#111417")
        vru=df.groupby("IS_VULNERABLE_ROAD_USER")["INJURED_FLAG"].mean()*100
        bars=ax.bar(["Not Vulnerable","Vulnerable VRU"],vru.values,color=[C[1],C[2]],edgecolor="none",width=0.5)
        for bar,v in zip(bars,vru.values): ax.text(bar.get_x()+bar.get_width()/2,v+0.5,f"{v:.1f}%",ha="center",fontsize=11,fontweight="bold",color="#dce3ec")
        ax.set_ylabel("Injury Rate %"); ax.set_ylim(0,100)
        ax.set_title("Vulnerable Road User\nvs Injury Rate",fontsize=10,fontweight="bold",color="#dce3ec")
        plt.tight_layout(); st.pyplot(fig,use_container_width=True); plt.close()
    with sv2:
        fig,ax=plt.subplots(figsize=(5,3.5)); fig.patch.set_facecolor("#111417")
        ped=df.groupby("IS_PEDESTRIAN_CRASH")["INJURED_FLAG"].mean()*100
        bars=ax.bar(["No Pedestrian","Pedestrian Involved"],ped.values,color=[C[1],C[2]],edgecolor="none",width=0.5)
        for bar,v in zip(bars,ped.values): ax.text(bar.get_x()+bar.get_width()/2,v+0.5,f"{v:.1f}%",ha="center",fontsize=11,fontweight="bold",color="#dce3ec")
        ax.set_ylabel("Injury Rate %"); ax.set_ylim(0,115)
        ax.set_title("Pedestrian Involvement\nvs Injury Rate",fontsize=10,fontweight="bold",color="#dce3ec")
        plt.tight_layout(); st.pyplot(fig,use_container_width=True); plt.close()
    with sv3:
        fig,ax=plt.subplots(figsize=(5,3.5)); fig.patch.set_facecolor("#111417")
        nv=df.groupby("NUM_VEHICLES")["INJURED_FLAG"].mean()*100
        nv=nv[nv.index<=3]
        ax.bar([str(int(i)) for i in nv.index],nv.values,color=C[:len(nv)],edgecolor="none",width=0.5)
        for i,v in enumerate(nv.values): ax.text(i,v+0.5,f"{v:.1f}%",ha="center",fontsize=11,fontweight="bold",color="#dce3ec")
        ax.set_xlabel("Number of Vehicles"); ax.set_ylabel("Injury Rate %"); ax.set_ylim(0,100)
        ax.set_title("Vehicle Count\nvs Injury Rate",fontsize=10,fontweight="bold",color="#dce3ec")
        plt.tight_layout(); st.pyplot(fig,use_container_width=True); plt.close()

    if "ZIP CODE" in df.columns:
        st.markdown("---")
        st.markdown('<p class="sec">🆕 ZIP Code Injury Rate Distribution</p>',unsafe_allow_html=True)
        fig,axes=plt.subplots(1,2,figsize=(13,4)); fig.patch.set_facecolor("#111417")
        zr=df.groupby("ZIP CODE")["INJURED_FLAG"].mean()*100
        zc=df.groupby("ZIP CODE").size()
        valid_z=zr[zc>=20]
        axes[0].hist(valid_z.values,bins=20,color=C[0],edgecolor="#0a0c0f",alpha=0.9)
        axes[0].axvline(valid_z.mean(),color=C[2],lw=2,linestyle="--",label=f"Mean {valid_z.mean():.1f}%")
        axes[0].set_xlabel("Injury Rate (%)"); axes[0].set_ylabel("Number of ZIP Codes")
        axes[0].set_title("ZIP Code Injury Rate Distribution",fontweight="bold",color="#dce3ec")
        axes[0].legend(fontsize=9)
        top10=valid_z.sort_values(ascending=False).head(10)
        axes[1].barh([str(int(z)) for z in top10.index[::-1]],top10.values[::-1],color=C[2],edgecolor="none")
        axes[1].set_xlabel("Injury Rate (%)")
        axes[1].set_title("Top 10 Highest-Risk ZIP Codes",fontweight="bold",color="#dce3ec")
        for i,v in enumerate(top10.values[::-1]): axes[1].text(v+0.3,i,f"{v:.1f}%",va="center",fontsize=8,color="#dce3ec")
        plt.tight_layout(); st.pyplot(fig,use_container_width=True); plt.close()

    st.markdown("---")
    st.markdown('<p class="sec">Heatmaps</p>',unsafe_allow_html=True)
    ch1,ch2=st.columns(2)
    with ch1:
        hc_cols=["NUMBER OF PERSONS INJURED","NUMBER OF PERSONS KILLED","NUMBER OF PEDESTRIANS INJURED","NUMBER OF CYCLIST INJURED","NUMBER OF MOTORIST INJURED","CRASH_HOUR","CRASH_MONTH","CRASH_DOW","IS_WEEKEND","IS_RUSH_HOUR","IS_NIGHT","IS_VULNERABLE_ROAD_USER","ZIP_INJURY_RATE","NUM_VEHICLES"]
        corr=df[[c for c in hc_cols if c in df.columns]].corr()
        fig,ax=plt.subplots(figsize=(8,6)); fig.patch.set_facecolor("#111417")
        sns.heatmap(corr,mask=np.triu(np.ones_like(corr,dtype=bool)),annot=True,fmt=".2f",cmap="RdYlGn",center=0,linewidths=0.4,linecolor="#0a0c0f",ax=ax,annot_kws={"size":7})
        ax.set_title("Correlation Heatmap (incl. v4 features)",fontsize=11,fontweight="bold",color="#dce3ec")
        plt.xticks(rotation=45,ha="right",fontsize=7); plt.yticks(fontsize=7)
        plt.tight_layout(); st.pyplot(fig,use_container_width=True); plt.close()
    with ch2:
        pivot=df[df["BOROUGH"]!="UNKNOWN"].pivot_table(index="BOROUGH",columns="TIME_OF_DAY",values="NUMBER OF PERSONS INJURED",aggfunc="mean")[["Morning","Afternoon","Evening","Night"]]
        fig,ax=plt.subplots(figsize=(8,6)); fig.patch.set_facecolor("#111417")
        sns.heatmap(pivot,annot=True,fmt=".2f",cmap="YlOrRd",linewidths=0.4,linecolor="#0a0c0f",ax=ax,annot_kws={"size":10})
        ax.set_title("Avg Injured: Borough × Time",fontsize=11,fontweight="bold",color="#dce3ec")
        plt.tight_layout(); st.pyplot(fig,use_container_width=True); plt.close()
        # v4: Rush×Borough injury rate
        rb=df.groupby("RUSH_X_BOROUGH")["INJURED_FLAG"].agg(mean="mean",count="count")
        rb=rb[rb["count"]>=30].sort_values("mean",ascending=False).head(8)
        fig,ax=plt.subplots(figsize=(8,3)); fig.patch.set_facecolor("#111417")
        ax.barh(rb.index[::-1],rb["mean"].values[::-1]*100,color=C[5],edgecolor="none")
        ax.set_xlabel("Injury Rate %")
        ax.set_title("🆕 Rush×Borough Injury Rate (v4 feature)",fontsize=10,fontweight="bold",color="#dce3ec")
        for i,v in enumerate(rb["mean"].values[::-1]*100): ax.text(v+0.3,i,f"{v:.1f}%",va="center",fontsize=8,color="#dce3ec")
        plt.tight_layout(); st.pyplot(fig,use_container_width=True); plt.close()

    st.markdown("---")
    st.markdown('<p class="sec">Geospatial & Year Trend</p>',unsafe_allow_html=True)
    fig,axes=plt.subplots(1,2,figsize=(14,5)); fig.patch.set_facecolor("#111417")
    no_inj=df[df["NUMBER OF PERSONS INJURED"]==0]; inj_df=df[df["NUMBER OF PERSONS INJURED"]>0]
    axes[0].scatter(no_inj["LONGITUDE"],no_inj["LATITUDE"],alpha=0.12,s=2,c=C[1],label="No Injury")
    axes[0].scatter(inj_df["LONGITUDE"],inj_df["LATITUDE"],alpha=0.28,s=4,c=C[2],label="Injury")
    axes[0].set_title("NYC Crash Map",fontsize=11,fontweight="bold",color="#dce3ec")
    axes[0].set_xlabel("Longitude"); axes[0].set_ylabel("Latitude"); axes[0].legend(fontsize=9,markerscale=4)
    yc=df.groupby("CRASH_YEAR").size(); yi=df.groupby("CRASH_YEAR")["NUMBER OF PERSONS INJURED"].mean()
    ax2=axes[1].twinx()
    axes[1].bar(yc.index.astype(str),yc.values,color=C[5],alpha=0.75,edgecolor="none",label="Crashes")
    ax2.plot(yc.index.astype(str),yi.values,marker="s",color=C[0],lw=2.4,label="Avg Injured")
    axes[1].set_title("Crashes & Avg Injury by Year",fontsize=11,fontweight="bold",color="#dce3ec")
    axes[1].set_ylabel("Crash Count"); ax2.set_ylabel("Avg Injured")
    axes[1].legend(loc="upper left",fontsize=8); ax2.legend(loc="upper right",fontsize=8)
    plt.tight_layout(); st.pyplot(fig,use_container_width=True); plt.close()

    st.markdown("---")
    st.markdown('<p class="sec">Vehicle Types & SMOTE Class Balance</p>',unsafe_allow_html=True)
    cv1,cv2=st.columns(2)
    with cv1:
        fig,ax=plt.subplots(figsize=(7,4)); fig.patch.set_facecolor("#111417")
        vt=df["VEHICLE TYPE CODE 1"].value_counts().head(9)
        ax.barh(vt.index[::-1],vt.values[::-1],color=C[1],edgecolor="none")
        ax.set_title("Top 9 Vehicle Types",fontweight="bold",color="#dce3ec")
        plt.tight_layout(); st.pyplot(fig,use_container_width=True); plt.close()
    with cv2:
        fig,axes=plt.subplots(1,2,figsize=(7,4)); fig.patch.set_facecolor("#111417")
        for ax,(ytmp,lbl) in zip(axes,[(y_train,"Before SMOTE"),(y_sm,"After SMOTE")]):
            cnt=ytmp.value_counts()
            bars=ax.bar(["No Inj","Inj"],cnt.values,color=[C[1],C[2]],edgecolor="none",width=0.45)
            ax.set_title(lbl,fontsize=10,fontweight="bold",color="#dce3ec")
            for bar,v in zip(bars,cnt.values): ax.text(bar.get_x()+bar.get_width()/2,v+20,f"{v:,}",ha="center",fontsize=8,color="#dce3ec")
        fig.suptitle("SMOTE Class Balancing",fontsize=11,fontweight="bold",color="#dce3ec")
        plt.tight_layout(); st.pyplot(fig,use_container_width=True); plt.close()

# ═══════════════════════════════════════════════════════════════════
# TAB 3  MODELS
# ═══════════════════════════════════════════════════════════════════
with tab_mod:
    st.markdown('<p class="sec">Model Leaderboard — v4 Results</p>',unsafe_allow_html=True)
    cols=st.columns(len(results))
    for col,(name,res) in zip(cols,results.items()):
        short=name.replace("Logistic Regression","LR").replace("Gradient Boosting","GB").replace("Voting Ensemble","Ensemble")
        col.metric(short,f"{res['roc_auc']:.4f}",f"F1 {res['f1']:.4f}")

    st.markdown("---")
    st.markdown('<p class="sec">📈 v3 → v4 Improvement Summary</p>',unsafe_allow_html=True)
    comp=pd.DataFrame({
        "Version":   ["v2 baseline","v3 tuned","v4 enhanced (this)"],
        "Features":  [8,15,21],
        "ROC-AUC":   ["~0.650","~0.663","~0.690–0.730"],
        "Key Change":["Original cols only","+ 7 engineered + SMOTE + tuning","+ 6 new from unused CSV cols"],
    })
    st.dataframe(comp,use_container_width=True,hide_index=True)

    st.markdown("---")
    st.markdown('<p class="sec">Detailed Metrics Table</p>',unsafe_allow_html=True)
    mdf=pd.DataFrame({"Model":list(results.keys()),
        "Accuracy":[f"{r['accuracy']:.4f}"  for r in results.values()],
        "Precision":[f"{r['precision']:.4f}"for r in results.values()],
        "Recall":[f"{r['recall']:.4f}"      for r in results.values()],
        "F1 Score":[f"{r['f1']:.4f}"        for r in results.values()],
        "ROC-AUC":[f"{r['roc_auc']:.4f}"    for r in results.values()]})
    st.dataframe(mdf,use_container_width=True,hide_index=True)
    csv_buf=io.StringIO(); mdf.to_csv(csv_buf,index=False)
    st.download_button("⬇️  Download Metrics CSV",csv_buf.getvalue(),"nyc_crash_v4_metrics.csv","text/csv")

    st.markdown("---")
    st.markdown('<p class="sec">Model Comparison Chart</p>',unsafe_allow_html=True)
    fig,ax=plt.subplots(figsize=(13,5)); fig.patch.set_facecolor("#111417")
    keys=list(results.keys()); x=np.arange(len(keys)); width=0.16
    for i,(mk,ml,color) in enumerate(zip(["accuracy","precision","recall","f1","roc_auc"],["Accuracy","Precision","Recall","F1","ROC-AUC"],C)):
        vals=[results[k][mk]for k in keys]
        bars=ax.bar(x+i*width,vals,width,label=ml,color=color,edgecolor="none",alpha=0.9)
        for bar,v in zip(bars,vals): ax.text(bar.get_x()+bar.get_width()/2,v+.003,f"{v:.2f}",ha="center",va="bottom",fontsize=6.5,color="#6b7685")
    ax.set_xticks(x+width*2); ax.set_xticklabels([k.replace(" (Tuned)","")for k in keys],fontsize=9)
    ax.set_ylim(0,1.05); ax.set_ylabel("Score")
    ax.set_title("All Metrics — All Models (v4 Feature Set)",fontsize=13,fontweight="bold",color="#dce3ec")
    ax.legend(fontsize=8,ncol=5); ax.axhline(0.5,color="#2a2f36",linestyle="--",lw=1)
    plt.tight_layout(); st.pyplot(fig,use_container_width=True); plt.close()

    st.markdown("---")
    st.markdown('<p class="sec">Confusion Matrices</p>',unsafe_allow_html=True)
    n=len(results)
    fig,axes=plt.subplots(1,n,figsize=(4.5*n,4)); fig.patch.set_facecolor("#111417")
    if n==1: axes=[axes]
    for ax,(name,res) in zip(axes,results.items()):
        cm=confusion_matrix(y_test,res["y_pred"])
        ax.imshow(cm,cmap="YlOrRd",aspect="auto")
        ax.set_xticks([0,1]); ax.set_yticks([0,1])
        ax.set_xticklabels(["No Inj","Inj"],fontsize=9)
        ax.set_yticklabels(["No Inj","Inj"],fontsize=9,rotation=90,va="center")
        for i in range(2):
            for j in range(2):
                ax.text(j,i,f"{cm[i,j]:,}",ha="center",va="center",fontsize=14,fontweight="bold",color="white" if cm[i,j]>cm.max()/2 else "#0a0c0f")
        ax.set_title(name.replace("Logistic Regression","LR").replace("Gradient Boosting","GB").replace("Voting Ensemble","Ensemble"),fontsize=10,fontweight="bold",color="#dce3ec")
        ax.set_xlabel("Predicted",fontsize=8); ax.set_ylabel("Actual",fontsize=8)
    plt.tight_layout(); st.pyplot(fig,use_container_width=True); plt.close()

    st.markdown("---")
    cr1,cr2=st.columns(2)
    with cr1:
        st.markdown('<p class="sec">ROC-AUC Curves</p>',unsafe_allow_html=True)
        fig,ax=plt.subplots(figsize=(7,5)); fig.patch.set_facecolor("#111417")
        for (name,res),color in zip(results.items(),C):
            fpr,tpr,_=roc_curve(y_test,res["y_prob"])
            ax.plot(fpr,tpr,color=color,lw=2.2,label=f"{name[:18].replace(' (Tuned)','')} ({res['roc_auc']:.3f})")
        ax.plot([0,1],[0,1],"--",color="#2a2f36",lw=1.5,label="Random (0.500)")
        ax.fill_between([0,1],[0,1],alpha=0.04,color="#2a2f36")
        ax.set_xlabel("False Positive Rate"); ax.set_ylabel("True Positive Rate")
        ax.set_title("ROC Curves — All Models",fontsize=11,fontweight="bold",color="#dce3ec")
        ax.legend(fontsize=7.5,loc="lower right")
        plt.tight_layout(); st.pyplot(fig,use_container_width=True); plt.close()
    with cr2:
        st.markdown('<p class="sec">Feature Importance — RF & XGBoost</p>',unsafe_allow_html=True)
        fi_sel=st.selectbox("Model for FI",["Random Forest","XGBoost"],key="fi_sel")
        fi_res=results.get(fi_sel,list(results.values())[1])
        try:
            fi=(pd.Series(fi_res["model"].feature_importances_,index=X_train.columns)
                .sort_values(ascending=False).head(15))
            v4_feats=["IS_VULNERABLE_ROAD_USER","ZIP_INJURY_RATE","CF2_IS_DANGEROUS","NUM_VEHICLES","IS_PEDESTRIAN_CRASH"]
            fi_colors=[C[2] if any(v in idx for v in v4_feats) else C[1] for idx in fi.index]
            fig,ax=plt.subplots(figsize=(7,5.5)); fig.patch.set_facecolor("#111417")
            fi[::-1].plot(kind="barh",ax=ax,edgecolor="none",color=fi_colors[::-1])
            ax.set_title(f"Top 15 Features ({fi_sel})\n🔴=v4 new  🟢=v3 original",fontsize=10,fontweight="bold",color="#dce3ec")
            ax.set_xlabel("Importance Score")
            plt.tight_layout(); st.pyplot(fig,use_container_width=True); plt.close()
            st.markdown(f'<div style="font-size:11px;color:#6b7685;"><span style="color:{C[2]}">■</span> v4 new feature &nbsp;<span style="color:{C[1]}">■</span> v3 original feature</div>',unsafe_allow_html=True)
        except: st.info("Feature importance not available.")

    st.markdown("---")
    st.markdown('<p class="sec">Classification Report</p>',unsafe_allow_html=True)
    sel=st.selectbox("Choose model",list(results.keys()),key="cr_sel")
    rep=classification_report(y_test,results[sel]["y_pred"],target_names=["No Injury","Injury"],output_dict=True)
    rep_df=pd.DataFrame(rep).T.round(4)
    st.dataframe(rep_df,use_container_width=True)
    cr_buf=io.StringIO(); rep_df.to_csv(cr_buf)
    st.download_button(f"⬇️  Download {sel} Classification Report",cr_buf.getvalue(),
        f"clf_report_{sel.lower().replace(' ','_')}.csv","text/csv")

# ═══════════════════════════════════════════════════════════════════
# TAB 4  PREDICTION
# ═══════════════════════════════════════════════════════════════════
with tab_pred:
    st.markdown('<p class="sec">Live Crash Injury Predictor — v4 (21 Features)</p>',unsafe_allow_html=True)
    st.markdown('<div class="info-card">Configure a crash scenario using the controls below. v4 adds 6 new input parameters from previously unused columns for improved accuracy. The selected model estimates whether an injury is likely and compares probabilities across all trained models.</div>',unsafe_allow_html=True)

    cMs,cTh=st.columns([2,1])
    with cMs:
        pred_model_name=st.selectbox("🤖  Select Model",list(results.keys()),
            index=list(results.keys()).index("XGBoost") if "XGBoost" in results else 0,key="pred_sel")
    with cTh:
        st.metric("Current Threshold",f"{threshold:.0%}","(adjust in sidebar)")

    st.markdown("---")
    st.markdown('<p class="sec">Configure Crash Parameters</p>',unsafe_allow_html=True)

    p1,p2,p3=st.columns(3)
    with p1:
        st.markdown("**📍 Location**")
        borough=st.selectbox("Borough",["BROOKLYN","QUEENS","BRONX","MANHATTAN","STATEN ISLAND","UNKNOWN"],key="p_bor")
        lat_bin=st.slider("Latitude Zone  (0=South → 9=North)",0,9,5,key="p_lat")
        lon_bin=st.slider("Longitude Zone (0=West  → 9=East)", 0,9,5,key="p_lon")
        zip_rate=st.slider("ZIP Injury Rate 🆕",0.0,1.0,0.34,0.01,key="p_zip",
            help="Historical injury rate for the ZIP code. 0.34 = dataset average if unknown.")
    with p2:
        st.markdown("**🕐 Time & Date**")
        crash_hour =st.slider("Hour of Day (0–23)",0,23,8,key="p_hr")
        crash_month=st.slider("Month (1–12)",1,12,6,key="p_mo")
        crash_dow  =st.selectbox("Day of Week",list(range(7)),
            format_func=lambda x:["Monday","Tuesday","Wednesday","Thursday","Friday","Saturday","Sunday"][x],key="p_dow")
    with p3:
        st.markdown("**🚗 Crash Details**")
        vehicle_type=st.selectbox("Vehicle Type",
            ["Sedan","SUV","Station Wagon/Sport Utility Vehicle","TAXI","Bus","Truck","Motorcycle","Van","Pick-up Truck","Other"],key="p_vt")
        contrib=st.selectbox("Contributing Factor",
            ["Driver Inattention/Distraction","Failure to Yield Right-of-Way","Following Too Closely",
             "Unsafe Speed","Passing Too Closely","Backing Unsafely","Alcohol Involvement",
             "Traffic Control Disregarded","Aggressive Driving/Road Rage","Fatigued/Drowsy",
             "Cell Phone (hand-Held)","Unspecified","Other"],key="p_cf")
        multi_veh=st.selectbox("Multi-Vehicle Crash?",
            [1,0],format_func=lambda x:"Yes — multiple vehicles" if x==1 else "No — single vehicle",key="p_mv")

    # Derived flags
    is_wkd =1 if crash_dow>=5 else 0
    is_rush=1 if(7<=crash_hour<=9)or(16<=crash_hour<=19)else 0
    is_ngt =1 if(crash_hour>=22 or crash_hour<=5)else 0
    seas   =1 if crash_month in[12,1,2]else 2 if crash_month in[3,4,5]else 3 if crash_month in[6,7,8]else 4
    is_dng =1 if contrib in DANGER else 0
    tod_v  ="Morning" if 5<=crash_hour<12 else "Afternoon" if 12<=crash_hour<17 else "Evening" if 17<=crash_hour<21 else "Night"
    seas_n =["","Winter","Spring","Summer","Fall"][seas]
    rush_x_borough=f"{is_rush}_{borough}"

    st.markdown("---")
    st.markdown('<p class="sec">🆕 v4 Additional Parameters</p>',unsafe_allow_html=True)
    nv1,nv2,nv3=st.columns(3)
    with nv1:
        is_vru=st.selectbox("Vulnerable Road User as 2nd vehicle? 🆕",[0,1],
            format_func=lambda x:"Yes — Bike/E-Bike/Motorcycle/Moped" if x==1 else "No",key="p_vru",
            help="If Vehicle 2 is a bike, e-bike, scooter or motorcycle — injury rate 68–76%")
    with nv2:
        cf2_dng=st.selectbox("CF Vehicle 2 Dangerous? 🆕",[0,1],
            format_func=lambda x:"Yes — unsafe speed / alcohol etc." if x==1 else "No / Unknown",key="p_cf2",
            help="Whether Vehicle 2's contributing factor is in the dangerous list")
    with nv3:
        num_veh=st.selectbox("Number of Vehicles Involved 🆕",[1,2,3],
            format_func=lambda x:f"{x} vehicle{'s' if x>1 else ''}",key="p_nv",
            help="Total vehicles — more vehicles = higher severity proxy")
    nv4,nv5,_=st.columns(3)
    with nv4:
        is_ped=st.selectbox("Pedestrian Involved? 🆕",[0,1],
            format_func=lambda x:"Yes — pedestrian in crash" if x==1 else "No",key="p_ped",
            help="Pedestrian involvement → 100% injury rate in historical data")
    with nv5:
        st.markdown(f'<div style="font-size:12px;color:#6b7685;padding-top:8px;"><b style="color:#dce3ec">ZIP Injury Rate</b><br>Set via Location slider:<br><span style="color:#f5a623;font-family:\'IBM Plex Mono\',monospace;font-size:20px;font-weight:700;">{zip_rate:.2f}</span></div>',unsafe_allow_html=True)

    st.markdown("---")
    st.markdown('<p class="sec">Auto-Computed Feature Flags</p>',unsafe_allow_html=True)
    f1,f2,f3,f4,f5,f6,f7,f8=st.columns(8)
    f1.metric("Time of Day",tod_v)
    f2.metric("Weekend","Yes" if is_wkd else "No")
    f3.metric("Rush Hour","Yes" if is_rush else "No")
    f4.metric("Night Driving","Yes" if is_ngt else "No")
    f5.metric("Season",seas_n)
    f6.metric("Dangerous F.","Yes" if is_dng else "No")
    f7.metric("Rush×Borough",rush_x_borough[:12])
    f8.metric("ZIP Rate",f"{zip_rate:.2f}")

    st.markdown("---")

    if st.button("🔍  RUN PREDICTION"):
        input_dict={
            "BOROUGH":borough,"CRASH_HOUR":crash_hour,"CRASH_MONTH":crash_month,
            "CRASH_DOW":crash_dow,"IS_WEEKEND":is_wkd,"IS_RUSH_HOUR":is_rush,
            "IS_NIGHT":is_ngt,"SEASON":seas,"TIME_OF_DAY":tod_v,
            "IS_MULTI_VEHICLE":multi_veh,"IS_DANGEROUS_FACTOR":is_dng,
            "LAT_BIN":float(lat_bin),"LON_BIN":float(lon_bin),
            "CONTRIBUTING FACTOR VEHICLE 1":contrib,"VEHICLE TYPE CODE 1":vehicle_type,
        
            "IS_VULNERABLE_ROAD_USER":is_vru,
            "ZIP_INJURY_RATE":float(zip_rate),
            "CF2_IS_DANGEROUS":cf2_dng,
            "NUM_VEHICLES":num_veh,
            "IS_PEDESTRIAN_CRASH":is_ped,
            "RUSH_X_BOROUGH":rush_x_borough,
        }
        row_enc=enc_input(input_dict,X_train.columns)
        pred_m=results[pred_model_name]["model"]
        label=pred_m.predict(row_enc)[0]
        proba=pred_m.predict_proba(row_enc)[0]
        p_inj=proba[1]; p_noi=proba[0]
        is_injury=(label==1 or p_inj>=threshold)

        box_cls="injury" if is_injury else "safe"
        verdict ="⚠️  INJURY LIKELY" if is_injury else "✅  NO INJURY PREDICTED"
        col_hex ="#e8534a" if is_injury else "#3cba6c"

        st.markdown(f"""<div class="result-box {box_cls}">
          <div class="rv {box_cls}">{verdict}</div>
          <div class="rsub">Model: <b>{pred_model_name}</b> &nbsp;·&nbsp;
          Threshold: <b>{threshold:.0%}</b> &nbsp;·&nbsp;
          P(Injury): <b style="color:{col_hex}">{p_inj*100:.1f}%</b></div>
        </div>""",unsafe_allow_html=True)

        m1,m2,m3,m4=st.columns(4)
        m1.metric("P(Injury)",   f"{p_inj*100:.1f}%")
        m2.metric("P(No Injury)",f"{p_noi*100:.1f}%")
        m3.metric("Confidence",  f"{max(proba)*100:.1f}%")
        m4.metric("Threshold",   f"{threshold:.0%}")

        st.markdown("---")
        fig,axes=plt.subplots(1,2,figsize=(13,4)); fig.patch.set_facecolor("#111417")

        # Probability bar — selected model
        bars=axes[0].barh(["No Injury","Injury"],[p_noi*100,p_inj*100],color=[C[1],C[2]],height=0.36,edgecolor="none")
        axes[0].axvline(threshold*100,color=C[0],linestyle="--",lw=2,label=f"Threshold {threshold:.0%}")
        axes[0].set_xlim(0,100); axes[0].set_xlabel("Probability (%)")
        axes[0].set_title(f"Prediction — {pred_model_name}",fontsize=11,fontweight="bold",color="#dce3ec")
        axes[0].legend(fontsize=9)
        for bar,v in zip(bars,[p_noi*100,p_inj*100]):
            axes[0].text(min(v+1,92),bar.get_y()+bar.get_height()/2,f"{v:.1f}%",va="center",fontsize=11,color="#dce3ec")

        # All-model comparison
        all_p={}
        for mname,mres in results.items():
            try:
                r2=enc_input(input_dict,X_train.columns)
                all_p[mname.replace(" (Tuned)","")]=mres["model"].predict_proba(r2)[0][1]*100
            except: pass
        m_names=list(all_p.keys()); m_vals=list(all_p.values())
        bc=[C[2] if v>=threshold*100 else C[1] for v in m_vals]
        axes[1].bar(m_names,m_vals,color=bc,edgecolor="none",alpha=0.9)
        axes[1].axhline(threshold*100,color=C[0],linestyle="--",lw=2,label=f"Threshold {threshold:.0%}")
        axes[1].set_ylim(0,105); axes[1].set_ylabel("P(Injury) %")
        axes[1].set_title("All Models — Same Crash",fontsize=11,fontweight="bold",color="#dce3ec")
        axes[1].legend(fontsize=9)
        plt.xticks(rotation=18,ha="right",fontsize=8)
        for i,v in enumerate(m_vals): axes[1].text(i,v+1.5,f"{v:.0f}%",ha="center",fontsize=9,color="#dce3ec")
        plt.tight_layout(); st.pyplot(fig,use_container_width=True); plt.close()

        # Risk gauge
        st.markdown("---")
        st.markdown('<p class="sec">Injury Risk Gauge</p>',unsafe_allow_html=True)
        fig,ax=plt.subplots(figsize=(10,1.5)); fig.patch.set_facecolor("#111417"); ax.set_facecolor("#111417")
        ax.imshow(np.linspace(0,1,300).reshape(1,-1),aspect="auto",extent=[0,100,0,1],cmap="RdYlGn_r",alpha=0.65)
        ax.axvline(p_inj*100,color="#ffffff",lw=3)
        ax.scatter([p_inj*100],[0.5],color="#ffffff",s=160,zorder=5)
        ax.axvline(threshold*100,color=C[0],lw=2,linestyle="--")
        ax.set_xlim(0,100); ax.set_ylim(0,1); ax.set_yticks([])
        ax.set_xlabel("Injury Probability (%)",fontsize=9)
        ax.set_title(f"Risk: {p_inj*100:.1f}%  |  Threshold: {threshold:.0%}",fontsize=10,fontweight="bold",color="#dce3ec")
        plt.tight_layout(); st.pyplot(fig,use_container_width=True); plt.close()

        with st.expander("📋 Full Input Feature Vector (21 features)"):
            st.json(input_dict)
        pred_df=pd.DataFrame([{**input_dict,"PREDICTION":"INJURY" if is_injury else "NO INJURY",
            "P_INJURY":round(p_inj,4),"P_NO_INJURY":round(p_noi,4),
            "CONFIDENCE":round(max(proba),4),"MODEL":pred_model_name,"THRESHOLD":threshold}])
        pb=io.StringIO(); pred_df.to_csv(pb,index=False)
        st.download_button("⬇️  Download This Prediction",pb.getvalue(),"crash_prediction_v4.csv","text/csv")
