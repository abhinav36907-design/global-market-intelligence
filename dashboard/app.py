import sys
from pathlib import Path
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from dashboard.utils.data_loader import load_dashboard_data
from dashboard.utils.historical_explorer import analyze_as_of, build_features

st.set_page_config(page_title="Global Market Intelligence", page_icon="🌐", layout="wide", initial_sidebar_state="expanded")

# ---------- Dark institutional theme ----------
BG, PANEL, PANEL2 = "#07111F", "#101D2D", "#142338"
BORDER, TEXT, MUTED = "#26384E", "#E7EEF7", "#91A3B8"
TEAL, BLUE, RED, AMBER, PURPLE = "#20C7A5", "#4EA1FF", "#FF6B78", "#F3B64B", "#A78BFA"

st.markdown(f"""
<style>
:root {{ color-scheme: dark; }}
.stApp {{ background: radial-gradient(ellipse at 78% -10%, #193653 0%, {BG} 48%); color:{TEXT}; }}
[data-testid="stHeader"] {{ background:rgba(7,17,31,.92); }}
[data-testid="stSidebar"] {{ background:#091625; border-right:1px solid {BORDER}; }}
[data-testid="stSidebar"] * {{ color:{TEXT}; }}
.block-container {{ padding:1.35rem clamp(1rem,2.4vw,2.4rem) 2.4rem; max-width:1680px; }}
h1,h2,h3,h4,p,label {{ color:{TEXT}; }}
h1 {{ line-height:1.18 !important; }}
h2,h3 {{ line-height:1.3 !important; margin-top:.7rem !important; }}
[data-testid="stMetric"] {{ min-height:118px; height:100%; box-sizing:border-box; background:linear-gradient(145deg,{PANEL2},{PANEL}); border:1px solid {BORDER}; border-radius:15px; padding:15px 16px; overflow:hidden; }}
[data-testid="stMetricLabel"] {{ color:{MUTED}; white-space:normal !important; overflow-wrap:anywhere; line-height:1.35; }}
[data-testid="stMetricValue"] {{ color:{TEXT}; white-space:normal !important; overflow-wrap:anywhere; line-height:1.15; font-size:clamp(1.15rem,2vw,1.8rem) !important; }}
[data-testid="stMetricDelta"] {{ white-space:normal !important; overflow-wrap:anywhere; }}
div[data-testid="stPlotlyChart"],div[data-testid="stDataFrame"] {{ background:{PANEL}; border:1px solid {BORDER}; border-radius:15px; padding:7px; min-width:0; }}
.eyebrow {{ color:{TEAL}; font-size:.72rem; font-weight:800; letter-spacing:.15em; line-height:1.5; }}
.hero {{ color:{TEXT}; font-size:clamp(1.55rem,3vw,2.15rem); font-weight:780; letter-spacing:-.035em; line-height:1.18; margin:.2rem 0 .35rem; overflow-wrap:anywhere; }}
.subtle {{ color:{MUTED}; font-size:.9rem; line-height:1.55; max-width:900px; }}
.panel {{ background:linear-gradient(145deg,{PANEL2},{PANEL}); border:1px solid {BORDER}; border-radius:16px; padding:clamp(14px,2vw,20px); min-width:0; }}
.panel-label {{ color:{MUTED}; font-size:.78rem; line-height:1.45; overflow-wrap:anywhere; }}
.panel-value {{ color:{TEXT}; font-size:clamp(1.2rem,2vw,1.55rem); font-weight:780; margin:.4rem 0; line-height:1.2; overflow-wrap:anywhere; }}
.stButton>button,.stDownloadButton>button {{ border-radius:10px; border:1px solid {BORDER}; min-height:2.6rem; font-weight:650; }}
.stButton>button[kind="primary"] {{ background:{TEAL}; color:#06151b; border:0; }}
[data-baseweb="select"] > div,[data-baseweb="input"] > div {{ border-radius:10px; }}
[data-testid="stExpander"] {{ border:1px solid {BORDER}; border-radius:12px; background:rgba(16,29,45,.55); }}
[data-testid="stTabs"] button {{ white-space:normal; height:auto; min-height:2.8rem; }}
[data-testid="stDataFrame"] {{ overflow-x:auto; max-width:100%; }}
[data-testid="stHorizontalBlock"] {{ gap:clamp(.55rem,1.2vw,1.1rem); align-items:stretch; }}
[data-testid="column"] {{ min-width:0 !important; }}
[data-testid="stMarkdownContainer"] {{ overflow-wrap:anywhere; }}
hr {{ border-color:{BORDER}; margin:1.2rem 0; }}
@media (max-width: 1050px) {{
  .block-container {{ padding-left:1rem; padding-right:1rem; }}
  [data-testid="stHorizontalBlock"] {{ flex-wrap:wrap; }}
  [data-testid="column"] {{ min-width:min(100%,260px) !important; flex:1 1 260px !important; }}
  [data-testid="stMetric"] {{ min-height:104px; }}
}}
@media (max-width: 640px) {{
  .block-container {{ padding-top:.8rem; }}
  [data-testid="column"] {{ min-width:100% !important; flex:1 1 100% !important; }}
  [data-testid="stMetric"] {{ min-height:unset; }}
  [data-testid="stPlotlyChart"] {{ padding:2px !important; }}
}}
</style>
""", unsafe_allow_html=True)

@st.cache_data(show_spinner="Loading portfolio datasets...")
def get_data():
    return load_dashboard_data()

data, missing, failed = get_data()

def frame(key):
    v = data.get(key)
    return v.copy() if isinstance(v, pd.DataFrame) else pd.DataFrame()

prices = frame("market_prices")
returns = frame("daily_returns")
assets_df = frame("asset_summary")
performance = frame("portfolio_performance")
wealth = frame("portfolio_wealth")
regimes = frame("regime_labels")
regime_summary = frame("regime_summary")
vol_pred = frame("volatility_predictions")
vol_compare = frame("volatility_comparison")
vol_importance = frame("volatility_importance")
var_df = frame("historical_var_cvar")
rolling = frame("rolling_risk")
stress = frame("stress_tests")
risk_contrib = frame("risk_contribution")
concentration = frame("portfolio_concentration")
var_backtest = frame("var_backtest")
corr = frame("correlation_matrix")

if prices.empty or assets_df.empty:
    st.error("Core market price or asset summary data is missing. Check processed CSVs and data_loader.py.")
    st.stop()

for d in [prices, returns, wealth, regimes, vol_pred, rolling]:
    if "Date" in d.columns:
        d["Date"] = pd.to_datetime(d["Date"], errors="coerce")
prices = prices.dropna(subset=["Date"]).sort_values("Date")
# Preserve the complete price history for point-in-time research. The sidebar
# analysis window below only scopes the portfolio workspace.
all_prices = prices.copy()
returns = returns.dropna(subset=["Date"]).set_index("Date").dropna(how="all") if "Date" in returns else pd.DataFrame()
ASSETS = [c for c in prices.columns if c != "Date"]
ASSET_TYPE = assets_df.drop_duplicates("Asset").set_index("Asset")["Asset_Type"].to_dict() if {"Asset","Asset_Type"}.issubset(assets_df.columns) else {}
LAST_DATE = prices["Date"].max()
FIRST_DATE = prices["Date"].min()

def money(x): return f"${x:,.0f}"
def pct(x): return f"{x:.2%}"
def safe(x, default=0.0):
    try:
        x=float(x)
        return x if np.isfinite(x) else default
    except (TypeError,ValueError):
        return default

def header(kicker, title, subtitle=None):
    description = f'<div class="subtle">{subtitle}</div>' if subtitle else ""
    st.markdown(f'<div class="eyebrow">{kicker}</div><div class="hero">{title}</div>{description}', unsafe_allow_html=True)

def chart(fig, height=340):
    fig.update_layout(
        height=height, paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color=TEXT, family="Inter,Arial"), margin=dict(l=18,r=18,t=58,b=24),
        legend=dict(orientation="h",y=1.02,yanchor="bottom",x=0,xanchor="left",font=dict(color=MUTED),itemclick="toggle",itemdoubleclick="toggleothers"),
        hoverlabel=dict(bgcolor=PANEL2,font_color=TEXT),
        xaxis=dict(gridcolor="#223247",zerolinecolor="#223247"),
        yaxis=dict(gridcolor="#223247",zerolinecolor="#223247")
    )
    return fig

def weighted_returns(w):
    cols=[a for a in w.index if a in returns.columns]
    if not cols: return pd.Series(dtype=float)
    return returns[cols].replace([np.inf,-np.inf],np.nan).fillna(0).mul(w.reindex(cols),axis=1).sum(axis=1)

def normalize(d):
    s=pd.Series(d,dtype=float).clip(lower=0)
    return s/s.sum() if s.sum()>0 else pd.Series(1/len(s),index=s.index)

def stats(r, capital):
    if r.empty: return {}
    curve=capital*(1+r).cumprod()
    dd=curve/curve.cummax()-1
    years=max(len(r)/252,1/252)
    vol=r.std()*np.sqrt(252)
    return {"curve":curve,"return":curve.iloc[-1]/capital-1,"cagr":(curve.iloc[-1]/capital)**(1/years)-1,
            "vol":vol,"sharpe":r.mean()*252/vol if vol else np.nan,"dd":dd.min(),"drawdown":dd}

# ---------- Navigation and simulator controls ----------
pages=["Overview","My Portfolio","Allocation & Rebalancing","Risk & Scenarios","Market Intelligence","Historical Market Explorer","Research & Analytics"]
st.sidebar.markdown("## 🌐 Global Market Intelligence")
st.sidebar.caption("INVESTMENT INTELLIGENCE PLATFORM")
page=st.sidebar.radio("WORKSPACE",pages,label_visibility="collapsed")
st.sidebar.divider()
st.sidebar.markdown("### Portfolio setup")
capital=st.sidebar.number_input("Starting capital (USD)",min_value=1000,max_value=100000000,value=100000,step=5000)
defaults=[a for a in ["AAPL","MSFT","NVDA","AMZN","GOOGL","SPY","QQQ","GLD"] if a in ASSETS]
selected=st.sidebar.multiselect("Assets in simulator",ASSETS,default=defaults)
st.sidebar.markdown("### Analysis window")
window = st.sidebar.selectbox("Historical period", ["Full history", "5 years", "3 years", "1 year", "Custom"], index=0)
if window == "Custom":
    date_pair = st.sidebar.date_input("Date range", value=(FIRST_DATE.date(), LAST_DATE.date()), min_value=FIRST_DATE.date(), max_value=LAST_DATE.date())
    if isinstance(date_pair, (tuple, list)) and len(date_pair) == 2:
        start_date, end_date = pd.Timestamp(date_pair[0]), pd.Timestamp(date_pair[1])
    else:
        start_date, end_date = FIRST_DATE, LAST_DATE
else:
    years = {"5 years": 5, "3 years": 3, "1 year": 1}
    start_date = LAST_DATE - pd.DateOffset(years=years[window]) if window in years else FIRST_DATE
    end_date = LAST_DATE
if start_date > end_date:
    start_date, end_date = end_date, start_date
returns = returns.loc[(returns.index >= start_date) & (returns.index <= end_date)]
prices = prices[(prices["Date"] >= start_date) & (prices["Date"] <= end_date)]
if prices.empty:
    if page == "Historical Market Explorer":
        prices = all_prices.copy()
    else:
        st.warning("The selected analysis window contains no available trading observations. Choose a wider date range.")
        st.stop()
if not prices.empty:
    LAST_DATE = prices["Date"].max()
    FIRST_DATE = prices["Date"].min()
for _dated in [regimes, vol_pred, rolling, wealth]:
    if "Date" in _dated.columns:
        _dated.drop(_dated[(_dated["Date"] < start_date) | (_dated["Date"] > end_date)].index, inplace=True)
if not selected and page == "Historical Market Explorer":
    selected = defaults
if not selected:
    st.sidebar.warning("Select at least one asset.")
    st.stop()
if "weights_input" not in st.session_state:
    st.session_state.weights_input={a:1.0 for a in selected}
for a in selected: st.session_state.weights_input.setdefault(a,1.0)
raw={a:safe(st.session_state.weights_input.get(a,1.0)) for a in selected}
weights=normalize(raw)
r=weighted_returns(weights)
if len(r) < 2 and page != "Historical Market Explorer":
    st.warning("The selected analysis window has fewer than two return observations. Choose a wider date range to calculate portfolio risk and performance metrics.")
    st.stop()
summary=stats(r,capital)
curve=summary.get("curve",pd.Series(dtype=float))
portfolio_value=float(curve.iloc[-1]) if not curve.empty else capital
last_prices=prices.iloc[-1]
st.sidebar.caption("Weights are normalized for simulation.")
st.sidebar.caption(f"Data: {FIRST_DATE:%b %Y} – {LAST_DATE:%b %Y}")
st.sidebar.caption("USD · Historical data · No trade execution")
if st.sidebar.button("↻ Refresh dashboard data", use_container_width=True):
    st.cache_data.clear()
    st.rerun()

def metrics(items):
    # Streamlit columns wrap through the responsive CSS above; labels and values
    # are allowed to wrap rather than collide at tablet/mobile widths.
    cols=st.columns(len(items))
    for c,(label,value,delta) in zip(cols,items):
        with c:
            st.metric(label,value,delta)

def allocation_chart(w,height=330):
    d=pd.DataFrame({"Asset":w.index,"Weight":w.values})
    f=px.pie(d,names="Asset",values="Weight",hole=.68)
    f.update_traces(textinfo="percent",marker=dict(line=dict(color=BG,width=2)))
    f.update_layout(showlegend=True,annotations=[dict(text=f"{len(w)}<br>assets",x=.5,y=.5,showarrow=False,font=dict(size=17,color=TEXT))])
    return chart(f,height)

# ---------- Overview ----------
if page=="Overview":
    header("PORTFOLIO COMMAND CENTER","Global portfolio overview","Performance, allocation, risk and market conditions in one decision-oriented workspace.")
    regime=str(regimes.sort_values("Date").iloc[-1]["Regime"]) if not regimes.empty and "Regime" in regimes else "Unavailable"
    regime_color=TEAL if "Bullish" in regime else RED if "Bearish" in regime else AMBER
    st.markdown(f'<div class="panel"><div class="eyebrow">LATEST MODEL-CLASSIFIED MARKET REGIME</div><div class="panel-value" style="color:{regime_color}">{regime}</div><div class="panel-label">Historical K-Means classification, not a forecast or trade signal.</div></div>',unsafe_allow_html=True)
    metrics([("SIMULATED VALUE",money(portfolio_value),f"Initial {money(capital)}"),
             ("CUMULATIVE RETURN",pct(summary.get("return",0)),"Historical weighted returns"),
             ("ANNUALIZED VOLATILITY",pct(summary.get("vol",0)),"Daily returns × √252"),
             ("MAX DRAWDOWN",pct(summary.get("dd",0)),"Peak-to-trough"),
             ("SHARPE RATIO",f"{summary.get('sharpe',np.nan):.2f}","Zero risk-free rate")])
    l,rr=st.columns([1.65,1])
    with l:
        st.markdown("### Portfolio performance vs SPY")
        period=st.radio("History",["All","5Y","3Y","1Y"],horizontal=True)
        cut={"1Y":pd.DateOffset(years=1),"3Y":pd.DateOffset(years=3),"5Y":pd.DateOffset(years=5)}
        sr=r.loc[r.index>=r.index.max()-cut[period]] if period in cut and not r.empty else r
        if not sr.empty:
            pc=capital*(1+sr).cumprod()
            f=go.Figure(go.Scatter(x=pc.index,y=pc,name="Simulated portfolio",line=dict(color=TEAL,width=3),fill="tozeroy",fillcolor="rgba(32,199,165,.08)"))
            if "SPY" in returns:
                spy=returns["SPY"].reindex(sr.index).fillna(0)
                f.add_trace(go.Scatter(x=spy.index,y=capital*(1+spy).cumprod(),name="SPY benchmark",line=dict(color=BLUE,width=2)))
            f.update_layout(yaxis_title="Value (USD)",hovermode="x unified")
            st.plotly_chart(chart(f,360),use_container_width=True,config={"displayModeBar":True,"displaylogo":False,"responsive":True,"scrollZoom":True})
    with rr:
        st.markdown("### Current allocation")
        st.plotly_chart(allocation_chart(weights),use_container_width=True)
    l,rr=st.columns([1.25,1])
    with l:
        st.markdown("### Holdings snapshot")
        h=pd.DataFrame({"Asset":weights.index,"Asset class":[ASSET_TYPE.get(a,"Other") for a in weights.index],
                        "Weight":[pct(weights[a]) for a in weights.index],
                        "Latest price":[f"${last_prices[a]:,.2f}" for a in weights.index],
                        "Estimated value":[money(portfolio_value*weights[a]) for a in weights.index]})
        st.dataframe(h,use_container_width=True,hide_index=True)
    with rr:
        st.markdown("### Portfolio signals")
        st.caption("Illustrative review thresholds only; these are not calibrated investment risk limits.")
        if summary.get("vol",0)>.30: st.warning("Historical volatility exceeds 30%. Review the allocation.")
        else: st.success("Historical volatility is below 30% for this simulated allocation.")
        if abs(summary.get("dd",0))>.25: st.warning("Historical maximum drawdown exceeds 25%.")
        else: st.info("Historical maximum drawdown is below 25%.")
        st.info(f"Latest model regime: {regime}. This label is not an investment recommendation.")
    st.caption("This is a historical portfolio simulator, not a funded brokerage account or live valuation.")

# ---------- My Portfolio ----------
elif page=="My Portfolio":
    header("PORTFOLIO CONSTRUCTION", "My portfolio")
    st.info("Edit weights below. Entered weights are normalized to 100% for calculations. No orders are placed.")
    st.caption("The selected weights are maintained through daily rebalancing in this historical simulation. Trading costs, taxes and slippage are excluded.")
    st.markdown("### Holdings and weights")
    cols=st.columns(3); edited={}
    for i,a in enumerate(selected):
        with cols[i%3]:
            edited[a]=st.number_input(f"{a} weight",0.0,100.0,float(min(100,raw[a])),1.0,key=f"edit_{a}")
    total=sum(edited.values())
    if total<=0: st.error("At least one weight must be positive."); st.stop()
    if abs(total-100)>.01: st.warning(f"Entered weights total {total:.1f}%; normalized to 100%.")
    live=normalize(edited); st.session_state.weights_input=edited
    lr=weighted_returns(live); ls=stats(lr,capital); lv=float(ls["curve"].iloc[-1]) if not lr.empty else capital
    metrics([("SIMULATED VALUE",money(lv),f"Initial {money(capital)}"),("CUMULATIVE RETURN",pct(ls.get("return",0)),"Historical simulation"),
             ("ANNUALIZED VOLATILITY",pct(ls.get("vol",0)),"Weighted daily returns"),("SHARPE RATIO",f"{ls.get('sharpe',np.nan):.2f}","Zero risk-free rate")])
    l,rr=st.columns([1,1.5])
    with l:
        st.markdown("### Allocation"); st.plotly_chart(allocation_chart(live),use_container_width=True)
    with rr:
        st.markdown("### Portfolio value history")
        f=go.Figure(go.Scatter(x=ls["curve"].index,y=ls["curve"].values,line=dict(color=TEAL,width=3),fill="tozeroy",fillcolor="rgba(32,199,165,.08)"))
        f.update_layout(yaxis_title="Value (USD)"); st.plotly_chart(chart(f,340),use_container_width=True,config={"displayModeBar":True,"displaylogo":False,"responsive":True,"scrollZoom":True})
    st.markdown("### Holdings detail")
    h=pd.DataFrame({"Asset":live.index,"Asset class":[ASSET_TYPE.get(a,"Other") for a in live.index],
                    "Weight":[pct(live[a]) for a in live.index],"Estimated value":[money(lv*live[a]) for a in live.index],
                    "Latest market price":[f"${last_prices[a]:,.2f}" for a in live.index]})
    st.dataframe(h,use_container_width=True,hide_index=True)
    export = pd.DataFrame({"Asset": live.index, "Weight": live.values, "Estimated_Value_USD": [lv*live[a] for a in live.index]})
    st.download_button("Download portfolio holdings (CSV)", export.to_csv(index=False).encode("utf-8"), "portfolio_holdings.csv", "text/csv", use_container_width=False)

# ---------- Allocation & Rebalancing ----------
elif page=="Allocation & Rebalancing":
    header("PORTFOLIO CONTROL","Allocation & rebalancing","Compare current simulated weights with target weights and estimate the notional trades required.")
    st.caption("Current weights come from My Portfolio. Target weights are user inputs. This page does not execute trades.")
    target_inputs={}; cols=st.columns(3)
    for i,a in enumerate(selected):
        with cols[i%3]:
            target_inputs[a]=st.number_input(f"{a} target weight",0.0,100.0,float(round(weights[a]*100,1)),1.0,key=f"target_{a}")
    target_total=sum(target_inputs.values())
    if target_total<=0: st.error("Target allocation must be positive."); st.stop()
    target=normalize(target_inputs)
    if abs(target_total-100)>.01: st.warning(f"Target weights total {target_total:.1f}%; normalized to 100%.")
    comp=pd.DataFrame({"Asset":selected,"Current": [weights[a] for a in selected],"Target":[target[a] for a in selected]})
    comp["Drift"]=comp["Current"]-comp["Target"]
    comp["Trade USD"]=(comp["Target"]-comp["Current"])*portfolio_value
    metrics([("PORTFOLIO VALUE",money(portfolio_value),""),("ASSETS OUTSIDE 2% BAND",str(int((comp["Drift"].abs()>.02).sum())),"Absolute weight drift"),("LARGEST DRIFT",pct(comp["Drift"].abs().max()),"Current minus target")])
    l,rr=st.columns([1.2,1])
    with l:
        st.markdown("### Current vs target weights")
        long=comp.melt(id_vars="Asset",value_vars=["Current","Target"],var_name="Allocation",value_name="Weight")
        f=px.bar(long,x="Asset",y="Weight",color="Allocation",barmode="group",color_discrete_map={"Current":BLUE,"Target":TEAL})
        f.update_layout(yaxis_tickformat=".0%",yaxis_title="Portfolio weight")
        st.plotly_chart(chart(f,360),use_container_width=True,config={"displayModeBar":True,"displaylogo":False,"responsive":True,"scrollZoom":True})
    with rr:
        st.markdown("### Estimated rebalance trades")
        t=comp[["Asset","Trade USD"]].copy()
        t["Action"]=np.where(t["Trade USD"]>0.5,"BUY",np.where(t["Trade USD"]<-.5,"SELL","HOLD"))
        t["Notional"]=t["Trade USD"].map(lambda x:money(abs(x)))
        st.dataframe(t[["Asset","Action","Notional"]],use_container_width=True,hide_index=True)
        st.caption("Excludes fees, taxes, liquidity and fractional-share constraints.")
    st.markdown("### Allocation drift")
    disp=comp.copy()
    for c in ["Current","Target","Drift"]: disp[c]=disp[c].map(pct)
    disp["Trade USD"]=disp["Trade USD"].map(lambda x:f"{'+' if x>0 else ''}{money(x)}")
    st.dataframe(disp,use_container_width=True,hide_index=True)
    st.download_button("Download rebalance estimate (CSV)", comp.to_csv(index=False).encode("utf-8"), "rebalance_estimate.csv", "text/csv")

# ---------- Risk & Scenarios ----------
elif page=="Risk & Scenarios":
    header("RISK MANAGEMENT","Risk & scenario laboratory","Inspect historical portfolio risk and apply user-defined shocks to the current simulated allocation.")
    confidence=st.select_slider("VaR confidence",options=[.95,.99],value=.95,format_func=lambda x:f"{x:.0%}")
    v=var_df[var_df["Confidence_Level"].round(2)==confidence] if {"Confidence_Level","Historical_VaR","Historical_CVaR"}.issubset(var_df.columns) else pd.DataFrame()
    v=v[v["Strategy"].astype(str).str.contains("Equal_Weight",case=False)] if not v.empty else v
    hv=safe(v["Historical_VaR"].iloc[0],np.nan) if not v.empty else np.nan
    hc=safe(v["Historical_CVaR"].iloc[0],np.nan) if not v.empty else np.nan
    metrics([("ANNUALIZED VOLATILITY",pct(summary.get("vol",0)),"Current simulated allocation"),("MAX DRAWDOWN",pct(summary.get("dd",0)),"Historical peak-to-trough"),
             (f"HISTORICAL VaR {confidence:.0%}",pct(abs(hv)) if np.isfinite(hv) else "N/A","Positive loss magnitude · equal-weight reference"),
             (f"HISTORICAL CVaR {confidence:.0%}",pct(abs(hc)) if np.isfinite(hc) else "N/A","Positive tail-loss magnitude · equal-weight reference")])
    st.markdown("### Hypothetical asset shock simulator")
    st.caption("These shocks are user assumptions, not model forecasts. Each shock is applied directly to its asset weight.")
    cols=st.columns(3); shocks={}
    for i,a in enumerate(selected):
        with cols[i%3]:
            shocks[a]=st.slider(f"{a} shock (%)",-50,50,0,1,key=f"shock_{a}")/100
    impact=sum(weights[a]*shocks[a] for a in selected)
    stressed=portfolio_value*(1+impact)
    a,b,c=st.columns(3)
    a.metric("Estimated portfolio impact",pct(impact))
    b.metric("Estimated value change",money(stressed-portfolio_value))
    c.metric("Stressed portfolio value",money(stressed))
    f=px.bar(pd.DataFrame({"Scenario":["Current","After shock"],"Value":[portfolio_value,stressed]}),x="Scenario",y="Value",color="Scenario",color_discrete_sequence=[BLUE,TEAL])
    f.update_layout(showlegend=False,yaxis_title="Portfolio value (USD)")
    st.plotly_chart(chart(f,280),use_container_width=True)
    if not rolling.empty and {"Strategy","Date","Drawdown","Rolling_Volatility_63D"}.issubset(rolling.columns):
        st.markdown("### Historical risk profile")
        strategy=st.selectbox("Backtest strategy",sorted(rolling["Strategy"].dropna().unique()))
        rr=rolling[rolling["Strategy"]==strategy].sort_values("Date")
        f=go.Figure(go.Scatter(x=rr["Date"],y=rr["Drawdown"],name="Drawdown",line=dict(color=RED),fill="tozeroy",fillcolor="rgba(255,107,120,.1)"))
        f.update_layout(yaxis_tickformat=".0%",yaxis_title="Drawdown")
        st.plotly_chart(chart(f,280),use_container_width=True)
        f=px.line(rr,x="Date",y="Rolling_Volatility_63D",title="63-day rolling volatility")
        f.update_layout(yaxis_tickformat=".0%",yaxis_title="Annualized volatility")
        st.plotly_chart(chart(f,280),use_container_width=True)
    l,rr=st.columns(2)
    with l:
        st.markdown("### Historical stress-period tests")
        st.caption("Precomputed results for the defined historical stress windows; not recalculated by the sidebar date filter.")
        if not stress.empty: st.dataframe(stress,use_container_width=True,hide_index=True)
        else: st.info("Stress test data unavailable.")
    with rr:
        st.markdown("### Risk contribution")
        if not risk_contrib.empty and {"Asset","Risk_Contribution_Percentage"}.issubset(risk_contrib.columns):
            rc=risk_contrib.copy()
            if "Strategy" in rc:
                strategy_names=sorted(rc["Strategy"].dropna().unique())
                chosen_strategy=st.selectbox("Risk contribution strategy",strategy_names,index=strategy_names.index("Equal_Weight") if "Equal_Weight" in strategy_names else 0)
                rc=rc[rc["Strategy"]==chosen_strategy]
            st.caption("Component contributions are calculated from the saved strategy weights and the latest 252-day asset covariance; they do not represent the custom sidebar allocation.")
            rc["Risk_Contribution_Share"]=rc["Risk_Contribution_Percentage"]/100
            f=px.bar(rc.sort_values("Risk_Contribution_Share"),x="Risk_Contribution_Share",y="Asset",orientation="h",color_discrete_sequence=[PURPLE])
            f.update_layout(xaxis_tickformat=".0%",xaxis_title="Share of total risk")
            st.plotly_chart(chart(f,300),use_container_width=True)
        else: st.info("Risk contribution data unavailable.")
    st.warning("Historical VaR/CVaR are full-sample summaries for the equal-weight reference strategy; they are not recalculated for the selected date window or custom allocation. Scenario shocks are separate one-period sensitivity estimates.")

# ---------- Market Intelligence ----------
elif page=="Market Intelligence":
    header("MARKET REGIME & FORECASTS","Market intelligence","Understand historical regime classification, market momentum and modelled forward volatility.")
    if not regimes.empty:
        latest=regimes.sort_values("Date").iloc[-1]
        cols=st.columns(4)
        cols[0].metric("Latest regime",str(latest["Regime"]))
        cols[1].metric("SPY close",f"${safe(latest.get('SPY_Close')):,.2f}")
        cols[2].metric("21D SPY momentum",pct(safe(latest.get("spy_momentum_21d"))))
        cols[3].metric("21D SPY volatility",pct(safe(latest.get("spy_volatility_21d"))))
        st.info("K-Means regime labels are historical classifications, not predictive guarantees or trading signals.")
        if {"Date","Regime","SPY_Close"}.issubset(regimes.columns):
            f=px.scatter(regimes,x="Date",y="SPY_Close",color="Regime",color_discrete_sequence=[RED,TEAL],title="SPY price by classified market regime")
            st.plotly_chart(chart(f,360),use_container_width=True,config={"displayModeBar":True,"displaylogo":False,"responsive":True,"scrollZoom":True})
        if not regime_summary.empty:
            st.markdown("### Regime profile"); st.dataframe(regime_summary,use_container_width=True,hide_index=True)
    if not vol_pred.empty and {"Asset","Date","Actual_Volatility","XGBoost_Prediction","Baseline_Prediction"}.issubset(vol_pred.columns):
        st.markdown("### Forward 21-trading-day volatility forecast")
        names=sorted(vol_pred["Asset"].dropna().unique())
        chosen=st.selectbox("Forecast asset",names,index=names.index("AAPL") if "AAPL" in names else 0)
        v=vol_pred[vol_pred["Asset"]==chosen].sort_values("Date"); last=v.iloc[-1]
        forecast_origin = pd.to_datetime(last["Date"]).strftime("%d %b %Y")
        target_end = pd.to_datetime(last["target_end_date"]).strftime("%d %b %Y")
        st.caption(f"Forecast origin: {forecast_origin} · Forward target window ends: {target_end}. The realized value is shown retrospectively for model evaluation; it was not known on the forecast date.")
        cols=st.columns(3)
        cols[0].metric("Realized forward 21-day volatility",pct(safe(last["Actual_Volatility"])))
        cols[1].metric("XGBoost forecast",pct(safe(last["XGBoost_Prediction"])))
        cols[2].metric("Rolling baseline",pct(safe(last["Baseline_Prediction"])))
        f=go.Figure()
        f.add_trace(go.Scatter(x=v["Date"],y=v["Actual_Volatility"],name="Actual",line=dict(color=TEXT)))
        f.add_trace(go.Scatter(x=v["Date"],y=v["XGBoost_Prediction"],name="XGBoost",line=dict(color=TEAL,width=2)))
        f.add_trace(go.Scatter(x=v["Date"],y=v["Baseline_Prediction"],name="Baseline",line=dict(color=AMBER,dash="dash")))
        f.update_layout(yaxis_tickformat=".0%",yaxis_title="Forward 21-day realized volatility")
        st.plotly_chart(chart(f,350),use_container_width=True,config={"displayModeBar":True,"displaylogo":False,"responsive":True,"scrollZoom":True})
        if not vol_compare.empty:
            st.markdown("### Model validation comparison")
            st.caption("Saved evaluation metrics for the held-out test period; they are not recalculated by the sidebar date filter.")
            st.dataframe(vol_compare,use_container_width=True,hide_index=True)
    else: st.info("Volatility forecast data unavailable.")

# ---------- Historical Market Explorer ----------
elif page=="Historical Market Explorer":
    header("POINT-IN-TIME MARKET RESEARCH","Historical market explorer","Reconstruct market conditions using observations available on or before a selected historical date. This is a historical analytical view, not a live signal.")
    st.info("The regime is refitted on the available history through the selected date. It is an in-sample classification and should not be interpreted as an out-of-sample forecast.")
    historical_feature_dates = build_features(all_prices.set_index("Date")).index
    if len(historical_feature_dates) < 252:
        st.error("The available market history is too short for the historical regime analysis.")
        st.stop()
    min_date = historical_feature_dates[251].date()
    max_date = all_prices["Date"].max().date()
    c1, c2 = st.columns([1, 1])
    with c1:
        requested_date = st.date_input("Historical date", value=max_date, min_value=min_date, max_value=max_date, key="historical_date")
    with c2:
        historical_asset = st.selectbox("Asset to inspect", ASSETS, index=ASSETS.index("SPY") if "SPY" in ASSETS else 0, key="historical_asset")
    try:
        historical_prices = all_prices.set_index("Date").sort_index()
        result = analyze_as_of(historical_prices, requested_date, historical_asset)
        st.caption(f"Requested date: {pd.Timestamp(requested_date):%d %b %Y} · Effective trading date: {result['as_of']:%d %b %Y}")
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Market regime", result["regime"])
        m2.metric(f"{historical_asset} close", f"${result['asset_price']:,.2f}")
        m3.metric("21-day momentum", pct(result["asset_momentum_21d"]))
        m4.metric("21-day annualized volatility", pct(result["asset_volatility_21d"]))
        st.markdown("### Market regime features")
        feature_labels = {"spy_momentum_21d":"SPY 21-day momentum", "spy_momentum_63d":"SPY 63-day momentum", "spy_momentum_200d":"SPY 200-day momentum", "spy_volatility_21d":"SPY 21-day volatility", "spy_volatility_63d":"SPY 63-day volatility", "spy_distance_from_200dma":"SPY distance from 200-day average", "spy_drawdown_252d":"SPY 252-day drawdown", "equity_breadth_21d":"Equity breadth", "equity_median_momentum_21d":"Median equity momentum", "equity_dispersion_21d":"Equity dispersion", "gold_momentum_21d":"Gold momentum", "gold_relative_momentum_21d":"Gold relative momentum"}
        feature_table = pd.DataFrame({"Feature": [feature_labels.get(k,k) for k in result["features"].index], "Value": result["features"].values})
        st.dataframe(feature_table, use_container_width=True, hide_index=True)
        l, rcol = st.columns(2)
        with l:
            st.markdown(f"### {historical_asset} historical price")
            hist_asset = result["prices_asof"][historical_asset].tail(252)
            f = px.line(x=hist_asset.index, y=hist_asset.values, labels={"x":"Date","y":"Price (USD)"})
            st.plotly_chart(chart(f, 330), use_container_width=True, config={"displayModeBar":True,"displaylogo":False,"responsive":True,"scrollZoom":True})
        with rcol:
            st.markdown("### Equal-weight reference portfolio")
            wealth_asof = result["portfolio_wealth"]
            f = px.line(x=wealth_asof.index, y=wealth_asof.values, labels={"x":"Date","y":"Growth of $1"})
            st.plotly_chart(chart(f, 330), use_container_width=True, config={"displayModeBar":True,"displaylogo":False,"responsive":True,"scrollZoom":True})
        q1,q2,q3,q4 = st.columns(4)
        q1.metric("Portfolio CAGR", pct(result["portfolio_cagr"]))
        q2.metric("Annualized volatility", pct(result["portfolio_volatility"]))
        q3.metric("Sharpe ratio (0% risk-free)", f"{result['portfolio_sharpe']:.2f}")
        q4.metric("Maximum drawdown", pct(result["portfolio_max_drawdown"]))
        st.caption("Portfolio metrics use an equal-weight, daily-rebalanced proxy across available tracked assets from the beginning of the available price history through the selected date. They are not the custom portfolio allocation configured in the sidebar.")
    except Exception as error:
        st.error(f"Historical analysis could not be generated: {error}")

# ---------- Research & Analytics ----------
elif page=="Research & Analytics":
    header("QUANTITATIVE RESEARCH","Research & analytics","Detailed diagnostics and historical evidence behind the portfolio intelligence tools.")
    t1,t2,t3,t4=st.tabs(["Strategy backtests","Asset research","Correlation","Model diagnostics"])
    with t1:
        st.markdown("### Historical strategy comparison")
        st.caption("Performance summary is the saved full-backtest result; the sidebar date window filters the displayed time series, not this precomputed summary.")
        if not performance.empty: st.dataframe(performance,use_container_width=True,hide_index=True)
        if not wealth.empty:
            f=go.Figure()
            for c in [x for x in wealth.columns if x not in ["Date","SPY_Benchmark"]]:
                f.add_trace(go.Scatter(x=wealth["Date"],y=wealth[c],name=c))
            if "SPY_Benchmark" in wealth: f.add_trace(go.Scatter(x=wealth["Date"],y=wealth["SPY_Benchmark"],name="SPY benchmark",line=dict(color=AMBER,dash="dash")))
            f.update_layout(yaxis_title="Historical wealth (USD)",hovermode="x unified")
            st.plotly_chart(chart(f,360),use_container_width=True,config={"displayModeBar":True,"displaylogo":False,"responsive":True,"scrollZoom":True})
        if not concentration.empty:
            st.markdown("### Portfolio concentration")
            st.caption("Latest saved rebalance snapshot for each backtest strategy.")
            st.dataframe(concentration,use_container_width=True,hide_index=True)
        if not var_backtest.empty:
            st.markdown("### VaR backtest coverage")
            st.caption("Full saved rolling backtest results; not recalculated by the sidebar date filter.")
            st.dataframe(var_backtest,use_container_width=True,hide_index=True)
    with t2:
        st.markdown("### Asset return and risk profile")
        st.caption("These asset-level metrics are precomputed over the full source history and are not recalculated by the sidebar date filter.")
        if {"Annualized_Return","Annualized_Volatility"}.issubset(assets_df.columns):
            f=px.scatter(assets_df,x="Annualized_Volatility",y="Annualized_Return",color="Asset_Type" if "Asset_Type" in assets_df else None,text="Asset",hover_name="Asset")
            f.update_traces(textposition="top center"); f.update_layout(xaxis_tickformat=".0%",yaxis_tickformat=".0%",xaxis_title="Annualized volatility",yaxis_title="Annualized return")
            st.plotly_chart(chart(f,390),use_container_width=True,config={"displayModeBar":True,"displaylogo":False,"responsive":True,"scrollZoom":True})
        st.dataframe(assets_df.sort_values("Annualized_Return",ascending=False),use_container_width=True,hide_index=True)
    with t3:
        st.markdown("### Cross-asset daily return correlation")
        st.caption("Full-sample correlation matrix from the processed research dataset.")
        if not corr.empty:
            cc=corr.set_index("Unnamed: 0") if "Unnamed: 0" in corr.columns else corr
            f=px.imshow(cc,text_auto=".2f",color_continuous_scale="RdBu_r",zmin=-1,zmax=1,aspect="auto")
            st.plotly_chart(chart(f,550),use_container_width=True,config={"displayModeBar":True,"displaylogo":False,"responsive":True,"scrollZoom":True})
        else: st.info("Correlation matrix unavailable.")
    with t4:
        st.markdown("### Volatility model feature importance")
        if {"Feature","Importance"}.issubset(vol_importance.columns):
            f=px.bar(vol_importance.sort_values("Importance"),x="Importance",y="Feature",orientation="h",color_discrete_sequence=[TEAL])
            st.plotly_chart(chart(f,330),use_container_width=True)
        if not vol_compare.empty: st.dataframe(vol_compare,use_container_width=True,hide_index=True)
        if not var_backtest.empty: st.markdown("### VaR backtesting"); st.dataframe(var_backtest,use_container_width=True,hide_index=True)

st.divider()
st.caption(f"GLOBAL MARKET INTELLIGENCE · Historical analytics and portfolio simulation · Latest market observation: {LAST_DATE:%d %b %Y}")
if missing or failed:
    with st.expander("Data loading diagnostics"):
        for name,error in {**missing,**failed}.items(): st.write(f"**{name}:** {error}")
