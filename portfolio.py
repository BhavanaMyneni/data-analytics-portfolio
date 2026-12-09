"""Fresh portfolio demonstrations. No coursework data or historical results are reproduced."""
from pathlib import Path
import argparse, json, hashlib, hmac, secrets, time
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split, GridSearchCV, TimeSeriesSplit
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.decomposition import PCA
from sklearn.linear_model import LinearRegression, Ridge, Lasso, LogisticRegression
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import MultinomialNB
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score, accuracy_score, f1_score, roc_auc_score
from sklearn.datasets import load_digits, load_breast_cancer
from sklearn.neural_network import MLPClassifier
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
import sqlite3

SEED = 42
def rng(): return np.random.default_rng(SEED)
def regression(y,p): return {"rmse":float(np.sqrt(mean_squared_error(y,p))),"mae":float(mean_absolute_error(y,p)),"r2":float(r2_score(y,p))}
def classification(y,p,prob=None):
    result={"accuracy":float(accuracy_score(y,p)),"f1_macro":float(f1_score(y,p,average="macro"))}
    if prob is not None: result["auc"]=float(roc_auc_score(y,prob))
    return result
def plot(out, name, labels, values, ylabel):
    fig,ax=plt.subplots(figsize=(8,4)); ax.bar(labels,values,color="#367b91"); ax.set_ylabel(ylabel); ax.tick_params(axis="x",rotation=20); fig.tight_layout(); fig.savefig(out/name,dpi=150); plt.close(fig)
def write(out, result):
    (out/"metrics.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
    return result

def housing(out, source=None):
    """Monthly panel regression using lagged predictors; no random split."""
    if source: df=pd.read_csv(source,parse_dates=["date"])
    else:
        r=rng(); dates=pd.date_range("2018-01-01",periods=108,freq="MS"); rows=[]
        for metro,base in zip(["Austin","DFW","Houston","San Antonio"],[340000,260000,230000,210000]):
            for i,date in enumerate(dates):
                price=base*(1+.004*i)+9000*np.sin(i/6)+r.normal(0,5000)
                rows.append((date,metro,price,price/170+r.normal(0,35),r.uniform(150,450),r.uniform(100,420)))
        df=pd.DataFrame(rows,columns=["date","metro","zhvi","rent","inventory","sales"])
    df=df.sort_values(["metro","date"]).copy()
    if (df[["zhvi","rent","inventory"]]<=0).any().any(): raise ValueError("Price, rent and inventory must be positive")
    df["log_price"]=np.log(df.zhvi); df["price_rent"]=df.zhvi/(12*df.rent); df["absorption"]=df.sales/df.inventory
    features=["log_price","price_rent","absorption"]
    for c in features:
        for lag in (1,3): df[f"{c}_lag{lag}"]=df.groupby("metro")[c].shift(lag)
    cols=[f"{c}_lag{lag}" for c in features for lag in (1,3)]
    df=df.dropna(subset=cols+["log_price"])
    X=df[["metro"]+cols]; y=df.log_price
    tr=df.date<"2024-01-01"; va=(df.date>="2024-01-01")&(df.date<"2026-01-01"); te=df.date>="2026-01-01"
    pre=ColumnTransformer([("metro",OneHotEncoder(handle_unknown="ignore"),["metro"]),("num",StandardScaler(),cols)])
    model=make_pipeline(pre,Ridge(alpha=1)); model.fit(X[tr],y[tr])
    result={"data":"CSV input" if source else "synthetic monthly panel","validation":regression(np.exp(y[va]),np.exp(model.predict(X[va]))),"test":regression(np.exp(y[te]),np.exp(model.predict(X[te])))}
    pred=df.loc[te,["date","metro","zhvi"]].copy(); pred["prediction"]=np.exp(model.predict(X[te])); pred.to_csv(out/"predictions.csv",index=False)
    plot(out,"metro_prices.png",df.groupby("metro").zhvi.median().index,df.groupby("metro").zhvi.median(),"Median ZHVI ($)")
    return write(out,result)

def admissions(out, source=None):
    """Institution-level regression with train-only imputation, scaling and PCA."""
    r=rng()
    if source: df=pd.read_csv(source); target="enrollment"
    else:
        n=3200; X=r.normal(size=(n,14)); X[:,5]=X[:,0]+r.normal(0,.1,n); y=np.maximum(0,2500+600*X[:,0]+350*X[:,1]+r.normal(0,250,n))
        X[r.random(X.shape)<.04]=np.nan; df=pd.DataFrame(X,columns=[f"feature_{i}" for i in range(14)]); df["enrollment"]=y; target="enrollment"
    X=df.drop(columns=target).select_dtypes(include="number"); y=df[target]
    Xtr,Xte,ytr,yte=train_test_split(X,y,test_size=.2,random_state=SEED)
    models={"OLS":LinearRegression(),"Ridge":Ridge(),"Lasso":Lasso(alpha=5,max_iter=5000),"PCA-Ridge":make_pipeline(PCA(n_components=.85),Ridge())}
    results={}
    for name,model in models.items():
        pipe=make_pipeline(SimpleImputer(strategy="median"),StandardScaler(),model); pipe.fit(Xtr,ytr); results[name]=regression(yte,pipe.predict(Xte))
    plot(out,"model_rmse.png",list(results),[v["rmse"] for v in results.values()],"Test RMSE"); return write(out,{"data":"CSV input" if source else "synthetic institutions","models":results})

def crime(out,source=None):
    """One-step rolling forecast; lag features use only observed prior weeks."""
    r=rng()
    if source: df=pd.read_csv(source,parse_dates=["date"]).sort_values("date"); series=df.set_index("date")["count"]
    else:
        t=np.arange(1320); series=pd.Series(6400+450*np.sin(2*np.pi*t/52)-.8*t+r.normal(0,190,len(t)),index=pd.date_range("2001-01-07",periods=len(t),freq="W"))
    frame=pd.DataFrame({"count":series})
    for lag in [1,2,4,12,26,52]: frame[f"lag{lag}"]=series.shift(lag)
    frame=frame.dropna(); n=int(len(frame)*.8); X=frame.drop(columns="count"); y=frame["count"]
    models={"seasonal_naive":X.iloc[n:]["lag52"].to_numpy()}
    ridge=GridSearchCV(make_pipeline(StandardScaler(),Ridge()),{"ridge__alpha":[.1,1,10]},cv=TimeSeriesSplit(4)); ridge.fit(X.iloc[:n],y.iloc[:n]); models["ridge"]=ridge.predict(X.iloc[n:])
    rf=RandomForestRegressor(n_estimators=80,min_samples_leaf=5,random_state=SEED); rf.fit(X.iloc[:n],y.iloc[:n]); models["random_forest"]=rf.predict(X.iloc[n:])
    # Optional Keras sequence models and ARIMA fitted on historical data only.
    try:
        import tensorflow as tf
        from tensorflow.keras import Sequential, Input
        from tensorflow.keras.layers import SimpleRNN, LSTM, GRU, Bidirectional, Dense
        tf.keras.utils.set_random_seed(SEED)
        scaler=StandardScaler().fit(series.iloc[:52+n].to_numpy().reshape(-1,1))
        z=scaler.transform(series.to_numpy().reshape(-1,1)).ravel()
        seq=np.array([z[i-52:i] for i in range(52,len(z))])[:,:,None]
        targets=z[52:]
        for name,layer in [("RNN",SimpleRNN(32)),("BiRNN",Bidirectional(SimpleRNN(32))),("LSTM",LSTM(32)),("GRU",GRU(32))]:
            net=Sequential([Input((52,1)),layer,Dense(1)])
            net.compile(optimizer="adam",loss="mse")
            net.fit(seq[:n],targets[:n],epochs=15,batch_size=32,verbose=0,shuffle=False)
            models[name]=scaler.inverse_transform(net.predict(seq[n:],verbose=0)).ravel()
    except ImportError: pass
    try:
        from statsmodels.tsa.arima.model import ARIMA
        hist=series.iloc[:52+n]; fit=ARIMA(hist.to_numpy(),order=(2,1,1)).fit()
        forecast=[]
        for val in series.iloc[52+n:]:
            forecast.append(float(fit.forecast(1)[0])); fit=fit.append([val],refit=False)
        models["ARIMA"]=np.array(forecast)
    except ImportError: pass
    results={k:regression(y.iloc[n:],p) for k,p in models.items()}
    pd.DataFrame({"actual":y.iloc[n:],**models}).to_csv(out/"predictions.csv")
    fig,ax=plt.subplots(figsize=(9,4)); ax.plot(y.iloc[n:],label="actual"); ax.plot(y.iloc[n:].index,models["ridge"],label="ridge"); ax.legend(); fig.tight_layout(); fig.savefig(out/"forecast.png"); plt.close(fig)
    return write(out,{"data":"CSV input" if source else "synthetic weekly counts","models":results,"evaluation":"one-step forecasts using actual prior weeks"})

def donor(out,source=None):
    """Two-stage donation probability and expected gift model; synthetic data only by default."""
    r=rng()
    if source: df=pd.read_csv(source)
    else:
        n=6002; X=r.normal(size=(n,8)); p=1/(1+np.exp(-(-1+1.4*X[:,0]+.7*X[:,1]))); donated=r.binomial(1,p); gift=np.where(donated,np.maximum(1,8+2*X[:,2]+r.normal(0,2,n)),0); df=pd.DataFrame(X,columns=[f"feature_{i}" for i in range(8)]); df["donated"]=donated; df["gift"]=gift
    X=df.drop(columns=["donated","gift"]).select_dtypes(include="number"); y=df.donated; gift=df.gift
    tr,te=train_test_split(np.arange(len(df)),test_size=.4,stratify=y,random_state=SEED)
    res={}; probs={}
    for name,model in {"logistic":LogisticRegression(max_iter=1000),"RF":RandomForestClassifier(n_estimators=100,min_samples_leaf=5,random_state=SEED),"KNN":KNeighborsClassifier(n_neighbors=15)}.items():
        pipe=make_pipeline(SimpleImputer(strategy="median"),StandardScaler(),model); pipe.fit(X.iloc[tr],y.iloc[tr]); p=pipe.predict_proba(X.iloc[te])[:,1]; probs[name]=p; res[name]=classification(y.iloc[te],pipe.predict(X.iloc[te]),p)
    positive=tr[y.iloc[tr].to_numpy()==1]
    reg=make_pipeline(SimpleImputer(strategy="median"),RandomForestRegressor(n_estimators=100,min_samples_leaf=5,random_state=SEED)); reg.fit(X.iloc[positive],gift.iloc[positive]); expected=probs["logistic"]*reg.predict(X.iloc[te]); cost=1.0; selected=expected>cost
    actual=gift.iloc[te].to_numpy(); result={"data":"CSV input" if source else "synthetic donors","models":res,"assumed_mailing_cost":cost,"selected":int(selected.sum()),"test_realized_net_on_selected":float((actual[selected]-cost).sum()),"test_mass_mail_net":float((actual-cost).sum())}
    plot(out,"auc.png",list(res),[m["auc"] for m in res.values()],"Test AUC"); return write(out,result)

def mta(out,source=None):
    """SQL KPI cleanup and aggregation; export Tableau-ready CSV."""
    r=rng()
    if source: df=pd.read_csv(source)
    else:
        rows=[]
        for year in range(2008,2022):
            for month in range(1,13):
                for mode in ["Bus","Subway"]:
                    rows.append((f"{year}-{month:02d}-01",mode,"On-time performance",round(r.uniform(65,98),2),90))
        df=pd.DataFrame(rows,columns=["date","mode","kpi","actual","target"]); df=pd.concat([df,df.iloc[:10]],ignore_index=True)
    with sqlite3.connect(":memory:") as conn:
        df.to_sql("raw_kpi",conn,index=False)
        query="""WITH clean AS (SELECT DISTINCT date(date) AS month, trim(mode) AS mode, trim(kpi) AS kpi, CAST(actual AS REAL) AS actual, CAST(target AS REAL) AS target FROM raw_kpi WHERE actual IS NOT NULL AND target IS NOT NULL AND date(date) IS NOT NULL),
        agg AS (SELECT month, mode, kpi, AVG(actual) AS actual, AVG(target) AS target FROM clean GROUP BY month,mode,kpi)
        SELECT *, actual-target AS variance, AVG(actual) OVER (PARTITION BY mode,kpi,strftime('%Y',month) ORDER BY month ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW) AS ytd_actual FROM agg ORDER BY month,mode,kpi"""
        clean=pd.read_sql_query(query,conn); (out/"analysis.sql").write_text(query)
    clean.to_csv(out/"tableau_kpis.csv",index=False); latest=clean.groupby("mode").actual.mean(); plot(out,"kpi_by_mode.png",latest.index,latest.values,"Mean actual KPI (demo units)")
    return write(out,{"data":"CSV input" if source else "synthetic KPI data","raw_rows":len(df),"clean_monthly_rows":len(clean)})

def fake_news(out,source=None):
    """Text-classification demo. Synthetic labels are topic cues, not truth judgments."""
    r=rng()
    if source: df=pd.read_csv(source)
    else:
        topics=["transport","weather","schools","energy","sports","science","libraries","housing"]
        rows=[]
        for i in range(480):
            y=i%2; topic=topics[i%len(topics)]; words=r.choice(["city","report","meeting","today","local","update"],3,replace=False)
            phrase=r.choice(["verified records","official minutes","documented evidence"] if not y else ["unconfirmed rumor","anonymous claim","unsupported assertion"])
            rows.append((f"{topic} {phrase} {' '.join(words)} bulletin {i}",y))
        df=pd.DataFrame(rows,columns=["text","label"])
    df=df.dropna(subset=["text","label"]).drop_duplicates("text"); Xtr,Xte,ytr,yte=train_test_split(df.text,df.label,test_size=.25,stratify=df.label,random_state=SEED)
    res={}
    for name,model in {"naive_bayes":MultinomialNB(),"logistic":LogisticRegression(max_iter=1000)}.items():
        pipe=make_pipeline(TfidfVectorizer(ngram_range=(1,2),min_df=2),model); pipe.fit(Xtr,ytr); res[name]=classification(yte,pipe.predict(Xte),pipe.predict_proba(Xte)[:,1])
    plot(out,"model_f1.png",list(res),[m["f1_macro"] for m in res.values()],"Macro F1")
    return write(out,{"data":"CSV input" if source else "synthetic text with intentionally separable cues; not real misinformation","models":res})

def chronic(out,source=None):
    """High-dimensional tabular FCNN demonstration; synthetic public-health indicators."""
    r=rng()
    if source: df=pd.read_csv(source)
    else:
        X=r.normal(size=(1200,45)); y=(X[:,0]+X[:,1]-.6*X[:,2]+r.normal(0,.5,len(X))>0).astype(int); X[r.random(X.shape)<.025]=np.nan; df=pd.DataFrame(X,columns=[f"indicator_{i}" for i in range(45)]); df["label"]=y
    X=df.drop(columns="label").select_dtypes(include="number"); y=df.label
    Xtr,Xte,ytr,yte=train_test_split(X,y,test_size=.25,stratify=y,random_state=SEED)
    pre=make_pipeline(SimpleImputer(strategy="median"),StandardScaler()); a=pre.fit_transform(Xtr); b=pre.transform(Xte)
    try:
        import torch
        from torch import nn
        torch.manual_seed(SEED); torch.set_num_threads(1)
        labels,yi=np.unique(ytr,return_inverse=True)
        net=nn.Sequential(nn.Linear(a.shape[1],64),nn.Tanh(),nn.Linear(64,32),nn.Tanh(),nn.Linear(32,len(labels)))
        opt=torch.optim.Adam(net.parameters(),lr=.001); loss=nn.CrossEntropyLoss()
        ds=torch.utils.data.TensorDataset(torch.tensor(a,dtype=torch.float32),torch.tensor(yi,dtype=torch.long))
        for _ in range(15):
            for xb,yb in torch.utils.data.DataLoader(ds,batch_size=64,shuffle=True):
                opt.zero_grad(); value=loss(net(xb),yb); value.backward(); opt.step()
        with torch.no_grad(): pred=labels[net(torch.tensor(b,dtype=torch.float32)).argmax(1).numpy()]
        backend="PyTorch FCNN"
    except ImportError:
        model=MLPClassifier(hidden_layer_sizes=(64,32),activation="tanh",max_iter=350,random_state=SEED); model.fit(a,ytr); pred=model.predict(b); backend="scikit-learn MLP fallback"
    return write(out,{"data":"CSV input" if source else "synthetic indicators, not CDC records","backend":backend,"test":classification(yte,pred)})

def deep_learning(out,source=None):
    """Public sklearn digits plus synthetic language sequence classification."""
    d=load_digits(); X=d.images/16.; y=d.target
    Xtr,Xte,ytr,yte=train_test_split(X,y,test_size=.25,stratify=y,random_state=SEED)
    try:
        import torch
        from torch import nn
        torch.manual_seed(SEED); torch.set_num_threads(1)
        net=nn.Sequential(nn.Conv2d(1,16,3,padding=1),nn.ReLU(),nn.MaxPool2d(2),nn.Conv2d(16,32,3,padding=1),nn.ReLU(),nn.Flatten(),nn.Linear(32*4*4,10))
        opt=torch.optim.Adam(net.parameters(),lr=.003); loss=nn.CrossEntropyLoss()
        ds=torch.utils.data.TensorDataset(torch.tensor(Xtr[:,None],dtype=torch.float32),torch.tensor(ytr,dtype=torch.long))
        for _ in range(6):
            for xb,yb in torch.utils.data.DataLoader(ds,batch_size=64,shuffle=True):
                opt.zero_grad(); v=loss(net(xb),yb); v.backward(); opt.step()
        with torch.no_grad(): pred=net(torch.tensor(Xte[:,None],dtype=torch.float32)).argmax(1).numpy()
        backend="PyTorch CNN"
    except ImportError:
        model=MLPClassifier(hidden_layer_sizes=(64,),max_iter=350,random_state=SEED); model.fit(Xtr.reshape(-1,64),ytr); pred=model.predict(Xte.reshape(-1,64)); backend="scikit-learn MLP fallback"
    # Character sequence classification using a clearly synthetic corpus.
    r=rng(); alphabet="abcdefghijklmnopqrstuvwxyz"; groups=["aeiou","bcdfg","hjklm"]
    texts=[]; labels=[]
    for i in range(600):
        label=i%3; texts.append("".join(r.choice(list(groups[label]+alphabet),12))); labels.append(label)
    a,b,c,e=train_test_split(texts,labels,test_size=.25,stratify=labels,random_state=SEED)
    language=make_pipeline(TfidfVectorizer(analyzer="char",ngram_range=(1,3)),LogisticRegression(max_iter=1000))
    language.fit(a,c)
    return write(out,{"data":"scikit-learn public digits (8x8), not MNIST; synthetic character sequences, not language identities","backend":backend,"test":classification(yte,pred),"character_baseline":classification(e,language.predict(b))})

def applied_ml(out,source=None):
    """Public benchmark classification + synthetic clustering exercise."""
    from sklearn.datasets import load_wine
    d=load_wine(); Xtr,Xte,ytr,yte=train_test_split(d.data,d.target,stratify=d.target,test_size=.25,random_state=SEED)
    model=RandomForestClassifier(n_estimators=100,random_state=SEED); model.fit(Xtr,ytr); results={"random_forest":classification(yte,model.predict(Xte))}
    try:
        from xgboost import XGBClassifier
        xgb=XGBClassifier(n_estimators=50,max_depth=3,random_state=SEED,n_jobs=1); xgb.fit(Xtr,ytr); results["xgboost"]=classification(yte,xgb.predict(Xte))
    except ImportError: pass
    scaled=StandardScaler().fit_transform(d.data); cluster=KMeans(n_clusters=3,n_init=10,random_state=SEED).fit_predict(scaled)
    # Synthetic epidemiological rates; aggregate counts before computing percentages.
    r=rng(); records=[]
    for country in ("Region A","Region B","Region C"):
        for week in range(52):
            cases=int(r.poisson(400)); deaths=int(r.binomial(cases,.015))
            records.append((country,week,cases,deaths))
    epi=pd.DataFrame(records,columns=["region","week","cases","deaths"])
    rates=epi.groupby("region")[["cases","deaths"]].sum()
    rates["reported_case_fatality_pct"]=100*rates.deaths/rates.cases
    rates.to_csv(out/"synthetic_case_fatality.csv")
    return write(out,{"data":"scikit-learn public wine benchmark plus synthetic epidemiology, not original loan or COVID data","models":results,"cluster_silhouette":float(silhouette_score(scaled,cluster))})

def titanic(out,source=None):
    """Titanic schema classification; synthetic passenger data unless CSV supplied."""
    r=rng()
    if source: df=pd.read_csv(source)
    else:
        n=891; sex=r.choice(["male","female"],n); cls=r.integers(1,4,n); age=r.uniform(1,80,n); fare=r.lognormal(3,.8,n); p=1/(1+np.exp(-(-.8+1.6*(sex=="female")-.55*(cls-1)-.015*(age-30)))); df=pd.DataFrame({"Sex":sex,"Pclass":cls,"Age":age,"Fare":fare,"Survived":r.binomial(1,p)}); df.loc[r.choice(n,60,replace=False),"Age"]=np.nan
    cols=["Sex","Pclass","Age","Fare"]; X=df[cols]; y=df.Survived
    Xtr,Xte,ytr,yte=train_test_split(X,y,test_size=.25,stratify=y,random_state=SEED)
    pre=ColumnTransformer([("cat",make_pipeline(SimpleImputer(strategy="most_frequent"),OneHotEncoder(handle_unknown="ignore")),["Sex"]),("num",make_pipeline(SimpleImputer(strategy="median"),StandardScaler()),["Pclass","Age","Fare"])])
    results={}
    for name,model in {"logistic":LogisticRegression(),"RF":RandomForestClassifier(n_estimators=100,min_samples_leaf=5,random_state=SEED)}.items():
        pipe=make_pipeline(pre,model); pipe.fit(Xtr,ytr); results[name]=classification(yte,pipe.predict(Xte),pipe.predict_proba(Xte)[:,1])
    plot(out,"survival_auc.png",list(results),[x["auc"] for x in results.values()],"AUC"); return write(out,{"data":"CSV input" if source else "synthetic Titanic-schema passengers","models":results})

class OneTimeCode:
    """Local demonstration only; server-side rate limiting and delivery are out of scope."""
    def __init__(self,ttl=120):
        self.secret=secrets.token_bytes(32); self.expires=time.monotonic()+ttl; self.used=False; self.attempts=0
        code=f"{secrets.randbelow(1000000):06d}"; self._digest=self._hash(code); self.demo_code=code
    def _hash(self,code): return hmac.new(self.secret,code.encode(),hashlib.sha256).digest()
    def verify(self,code):
        if self.used or self.attempts>=3 or time.monotonic()>=self.expires: return False
        self.attempts+=1
        if hmac.compare_digest(self._digest,self._hash(code)): self.used=True; return True
        return False

def payment(out,source=None):
    """Test-only two-factor flow using mock identity matching, no real payment or biometrics."""
    r=rng(); enrolled=r.normal(size=32); sample=enrolled+r.normal(0,.03,32); impostor=r.normal(size=32)
    def score(a,b): return float(np.dot(a,b)/(np.linalg.norm(a)*np.linalg.norm(b)))
    otp=OneTimeCode(); accepted=score(enrolled,sample)>.95 and otp.verify(otp.demo_code); replay=otp.verify(otp.demo_code); rejected=score(enrolled,impostor)<.95
    assert accepted and not replay and rejected
    return write(out,{"data":"synthetic embeddings only; not a deployed face-recognition or payment system","mock_match":accepted,"impostor_rejected":rejected,"otp_replay_rejected":not replay})

PROJECTS={"housing":housing,"admissions":admissions,"crime":crime,"donor":donor,"mta":mta,"fake-news":fake_news,"chronic":chronic,"deep-learning":deep_learning,"applied-ml":applied_ml,"titanic":titanic,"payment":payment}
def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument("project",choices=[*PROJECTS,"all"]); p.add_argument("--csv"); p.add_argument("--output",default="outputs"); a=p.parse_args()
    if a.csv and a.project=="all": p.error("--csv requires one project")
    if a.csv and a.project in {"deep-learning","applied-ml","payment"}: p.error("This demo uses its built-in data only")
    for name in PROJECTS if a.project=="all" else [a.project]:
        out=Path(a.output)/name; out.mkdir(parents=True,exist_ok=True); print(name,json.dumps(PROJECTS[name](out,a.csv)))
if __name__=="__main__": main()
