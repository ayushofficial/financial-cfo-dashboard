import streamlit as st
import pandas as pd
import yfinance as yf
import numpy as np
import plotly.graph_objects as go

# ======================================================
# 1. ROBUST DATA ENGINE (ALL METRICS)
# ======================================================

@st.cache_data(ttl=3600)
def get_financial_data(ticker):
    """Fetches data and ensures ONLY serializable types (df, float) are returned."""
    try:
        stock = yf.Ticker(ticker)
        is_ = stock.financials
        bs = stock.balance_sheet
        cf = stock.cashflow

        if is_.empty or bs.empty or cf.empty or len(is_.columns) < 2:
            return None

        try:
            mkt_cap = float(stock.fast_info['market_cap'])
        except:
            mkt_cap = 0.0

        try:
            beta = float(stock.info.get("beta", 1.0))
        except:
            beta = 1.0

        return is_, bs, cf, mkt_cap, beta
    except Exception as e:
        return None
def get_historical_df(ticker):
    """Fetches 4–5 years of historical financial data for strategic trend analysis."""
    try:
        stock = yf.Ticker(ticker)

        is_ = stock.financials.T
        bs = stock.balance_sheet.T
        cf = stock.cashflow.T

        df = pd.DataFrame(index=is_.index)

        # --- P&L ---
        df["Revenue"] = get_series(is_, ["Total Revenue", "Total Sales"])
        df["Net Income"] = get_series(is_, ["Net Income", "Net Income Common Stockholders"])
        df["EBIT"] = get_series(is_, ["Operating Income", "EBIT"])
        df["Interest"] = get_series(is_, ["Interest Expense"]).abs()

        # --- Balance Sheet ---
        df["Total Assets"] = get_series(bs, ["Total Assets"])
        df["Total Equity"] = get_series(bs, ["Stockholders Equity", "Total Equity Gross Minority Interest"])
        df["Total Debt"] = get_series(bs, ["Total Debt"])

        # --- Ratios ---
        df["Net Margin %"] = (df["Net Income"] / df["Revenue"]) * 100
        df["Operating Margin %"] = (df["EBIT"] / df["Revenue"]) * 100
        df["Debt-to-Equity"] = df["Total Debt"] / df["Total Equity"]
        df["Asset Turnover"] = df["Revenue"] / df["Total Assets"]
        df["Interest Coverage"] = df["EBIT"] / df["Interest"].replace(0, np.nan)

        df.index = pd.to_datetime(df.index)
        df = df.sort_index()

        return df.dropna(how="all")

    except:
        return None

def get_val(df, names, col, default=0.0):
    for name in names:
        if name in df.index:
            try:
                val = float(df.loc[name, col])
                if not np.isnan(val): return val
            except:
                continue
    return default
def calculate_advanced_metrics(ticker):
    data = get_financial_data(ticker)
    if not data: return None

    is_, bs, cf, mkt_cap, beta = data
    t = is_.columns[0]
    t_1 = is_.columns[1]

    # --- CORE VARIABLES ---
    ni = get_val(is_, ["Net Income", "Net Income Common Stockholders"], t)
    cfo = get_val(cf, ["Operating Cash Flow", "Total Cash From Operating Activities"], t)
    sales = get_val(is_, ["Total Revenue", "Total Sales"], t)
    sales_prev = get_val(is_, ["Total Revenue", "Total Sales"], t_1)
    cogs = get_val(is_, ["Cost Of Revenue", "Cost of Goods Sold"], t)
    cogs_prev = get_val(is_, ["Cost Of Revenue", "Cost of Goods Sold"], t_1)
    op_income = get_val(is_, ["Operating Income", "EBIT"], t)
    
    ebitda = get_val(is_, ["EBITDA", "Normalized EBITDA"], t)
    dep = get_val(cf, ["Depreciation", "Depreciation And Amortization"], t)
    if ebitda == 0: ebitda = op_income + dep

    # Balance Sheet
    total_assets = get_val(bs, ["Total Assets"], t)
    total_assets_prev = get_val(bs, ["Total Assets"], t_1)
    total_equity = get_val(bs, ["Stockholders Equity", "Total Equity Gross Minority Interest"], t)
    minority_interest = get_val(bs, ["Minority Interest"], t)
    total_debt = get_val(bs, ["Total Debt"], t)
    
    # Liability Fix
    total_liab = get_val(bs, ["Total Liabilities Net Minority Interest", "Total Liabilities"], t)
    if total_liab <= 0 or (total_assets > 0 and total_liab < 0.01 * total_assets):
        total_liab = total_assets - total_equity - minority_interest

    cash = get_val(bs, ["Cash And Cash Equivalents"], t)
    receivables = get_val(bs, ["Receivables", "Accounts Receivable"], t)
    receivables_prev = get_val(bs, ["Receivables", "Accounts Receivable"], t_1)
    
    curr_liab = get_val(bs, ["Current Liabilities"], t)
    curr_assets = get_val(bs, ["Current Assets"], t)
    curr_assets_prev = get_val(bs, ["Current Assets"], t_1)
    
    wc = get_val(bs, ["Working Capital"], t)
    if wc == 0: wc = curr_assets - curr_liab
    
    inv = get_val(bs, ["Inventory", "Inventories"], t)
    inv_prev = get_val(bs, ["Inventory", "Inventories"], t_1)
    
    re = get_val(bs, ["Retained Earnings"], t)

    # Cash Flow
    capex = abs(get_val(cf, ["Capital Expenditure"], t))
    fcf = cfo - capex

    # --- 1. MONTIER C-SCORE (0-6) ---
    # Check 1: NI > CFO
    c_score = 0
    if ni > cfo: c_score += 1
    # Check 2: DSO Rising
    dso = (receivables / sales) * 365 if sales else 0
    dso_prev = (receivables_prev / sales_prev) * 365 if sales_prev else 0
    if dso > dso_prev: c_score += 1
    # Check 3: Inventory Days Rising
    dio = (inv / cogs) * 365 if cogs else 0
    dio_prev = (inv_prev / cogs_prev) * 365 if cogs_prev else 0
    if dio > dio_prev: c_score += 1
    # Check 4: Other Current Assets Rising
    oca = curr_assets - cash - receivables - inv
    oca_prev = curr_assets_prev - get_val(bs, ["Cash"], t_1) - receivables_prev - inv_prev
    if (oca/total_assets) > (oca_prev/total_assets_prev): c_score += 1
    # Check 5: Depreciation Falling
    ppe = get_val(bs, ["Net PPE"], t)
    ppe_prev = get_val(bs, ["Net PPE"], t_1)
    dep_rate = dep / (dep + ppe) if (dep+ppe) > 0 else 0
    dep_rate_prev = get_val(cf, ["Depreciation"], t_1) / (get_val(cf, ["Depreciation"], t_1) + ppe_prev) if (get_val(cf, ["Depreciation"], t_1) + ppe_prev) > 0 else 0
    if dep_rate < dep_rate_prev: c_score += 1
    # Check 6: Acquisition Growth
    if (total_assets - total_assets_prev)/total_assets_prev > 0.10: c_score += 1

    # --- 2. ALTMAN Z-SCORE (BROKEN DOWN) ---
    z_score = 0
    x1, x2, x3, x4, x5 = 0, 0, 0, 0, 0
    
    if total_assets > 0 and total_liab > 0:
        # X1: Liquidity
        x1 = wc / total_assets
        # X2: Accumulated Profitability
        x2 = re / total_assets
        # X3: Operational Efficiency
        x3 = op_income / total_assets
        # X4: Market Leverage (Capped)
        x4_raw = mkt_cap / total_liab
        x4 = min(x4_raw, 20) 
        # X5: Asset Turnover
        x5 = sales / total_assets
        
        z_score = (1.2 * x1) + (1.4 * x2) + (3.3 * x3) + (0.6 * x4) + (1.0 * x5)
    
    if z_score > 20: z_score = 0.0

    # --- 3. OTHER SCORES ---
    # Piotroski F-Score (Simplified logic from before)
    f_score = 0
    if ni > 0: f_score += 1
    if cfo > 0: f_score += 1
    if (ni/total_assets) > (get_val(is_, ["Net Income"], t_1)/total_assets_prev): f_score += 1
    if cfo > ni: f_score += 1
    if get_val(bs, ["Long Term Debt"], t) < get_val(bs, ["Long Term Debt"], t_1): f_score += 1
    if (curr_assets/curr_liab) > (curr_assets_prev/get_val(bs, ["Current Liabilities"], t_1)): f_score += 1
    if get_val(bs, ["Share Issued"], t) <= get_val(bs, ["Share Issued"], t_1): f_score += 1
    if ((sales-cogs)/sales) > ((sales_prev-cogs_prev)/sales_prev): f_score += 1
    if (sales/total_assets) > (sales_prev/total_assets_prev): f_score += 1

    # Beneish M-Score
    dsri = (receivables / sales) / (receivables_prev / sales_prev) if sales_prev and receivables_prev else 1.0
    gmi = ((sales_prev-cogs_prev)/sales_prev) / ((sales-cogs)/sales) if ((sales-cogs)/sales) else 1.0
    aqi = (1 - (curr_assets + ppe)/total_assets) if total_assets else 1.0
    sgi = sales / sales_prev if sales_prev else 1.0
    m_score = -4.84 + 0.92*dsri + 0.528*gmi + 0.404*aqi + 0.892*sgi

    # Sloan & SGR
    avg_assets = (total_assets + total_assets_prev) / 2
    sloan_ratio = ((ni - cfo) / avg_assets) * 100 if avg_assets else 0
    
    div_payout = 0.0
    try:
        div_payout = (stock.info.get('dividendRate', 0) / stock.info.get('trailingEps', 1))
    except: div_payout = 0.0
    sgr = ((ni / total_equity) * (1 - div_payout)) * 100 if total_equity else 0
    act_growth = ((sales - sales_prev) / sales_prev) * 100 if sales_prev else 0

    # Common Metrics
    tax_rate = 0.25
    nopat = op_income * (1 - tax_rate)
    invested_capital = total_equity + total_debt
    if invested_capital <= 0: invested_capital = total_assets - curr_liab
    roic = (nopat / invested_capital) * 100 if invested_capital > 0 else 0
    
    rf = 0.07; rm = 0.05
    cost_equity = rf + (beta * rm)
    interest = abs(get_val(is_, ["Interest Expense"], t))
    cost_debt = (interest / total_debt) if total_debt > 0 else 0.08
    cost_debt_after_tax = cost_debt * (1 - tax_rate)
    total_cap = mkt_cap + total_debt
    wacc = (( (mkt_cap/total_cap) * cost_equity) + ( (total_debt/total_cap) * cost_debt_after_tax)) * 100 if total_cap else 0

    ocf_ratio = cfo / curr_liab if curr_liab else 0
    opex = (sales - cogs) - op_income
    daily_cash_exp = (cogs + opex) / 365 if (cogs + opex) > 0 else 0
    dir_days = (cash + receivables) / daily_cash_exp if daily_cash_exp else 0
    
    int_coverage = op_income / interest if interest > 0 else 999
    ccc = dio + dso - ((get_val(bs, ["Accounts Payable"], t)/cogs)*365) if cogs else 0

    return {
        "Ticker": ticker,
        # THE 6 SIGNALS
        "Altman Z-Score": round(z_score, 2),
        "Piotroski F-Score": int(f_score),
        "Beneish M-Score": round(m_score, 2),
        "Montier C-Score": int(c_score),
        "Sloan Ratio %": round(sloan_ratio, 2),
        "SGR %": round(sgr, 2),
        
        # Z-SCORE COMPONENTS (For CEO Tab)
        "Z_X1": round(x1, 3), # Working Capital / Assets
        "Z_X2": round(x2, 3), # Retained Earnings / Assets
        "Z_X3": round(x3, 3), # EBIT / Assets
        "Z_X4": round(x4, 3), # Market Cap / Liab
        "Z_X5": round(x5, 3), # Sales / Assets
        
        # OTHER
        "Sales Growth %": round(act_growth, 2),
        "ROIC": round(roic, 2),
        "WACC": round(wacc, 2),
        "OCF Ratio": round(ocf_ratio, 2),
        "DIR (Days)": round(dir_days, 1),
        "Interest Coverage": round(int_coverage, 2),
        "CCC (Days)": round(ccc, 1),
        "Gross Margin %": round(( (sales-cogs)/sales )*100, 2),
        "Operating Margin %": round((op_income/sales)*100, 2),
        "Net Margin %": round((ni/sales)*100, 2),
        "EBITDA Margin %": round((ebitda/sales)*100, 2),
        "FCF Margin %": round((fcf/sales)*100, 2)
    }

def get_historical_df(ticker):
    """Fetches 4-5 years of historical data for plotting trends."""
    try:
        stock = yf.Ticker(ticker)
        is_ = stock.financials.T  # Transpose to get Years as Index
        bs = stock.balance_sheet.T
        cf = stock.cashflow.T
        
        # Merge key metrics
        # We need to handle cases where index formats differ (dates vs strings)
        # So we align by year.
        
        df = pd.DataFrame()
        
        # 1. P&L Metrics
        df["Revenue"] = get_series(is_, ["Total Revenue", "Total Sales"])
        df["Net Income"] = get_series(is_, ["Net Income", "Net Income Common Stockholders"])
        df["EBIT"] = get_series(is_, ["Operating Income", "EBIT"])
        df["Interest"] = get_series(is_, ["Interest Expense"]).abs()
        
        # 2. Balance Sheet Metrics
        df["Total Assets"] = get_series(bs, ["Total Assets"])
        df["Total Equity"] = get_series(bs, ["Stockholders Equity", "Total Equity Gross Minority Interest"])
        df["Total Debt"] = get_series(bs, ["Total Debt"])
        
        # 3. Margins & Ratios
        df["Net Margin %"] = (df["Net Income"] / df["Revenue"]) * 100
        df["Operating Margin %"] = (df["EBIT"] / df["Revenue"]) * 100
        df["Debt-to-Equity"] = df["Total Debt"] / df["Total Equity"]
        df["Asset Turnover"] = df["Revenue"] / df["Total Assets"]
        df["Interest Coverage"] = df["EBIT"] / df["Interest"]
        
        # Sort chronologically (Oldest -> Newest)
        df.index = pd.to_datetime(df.index)
        df = df.sort_index()
        
        return df
    except:
        return None

def get_series(df, cols):
    """Helper to extract a Series based on multiple possible column names."""
    for col in cols:
        if col in df.columns:
            return df[col]
    return pd.Series(0, index=df.index)

def generate_ai_prescription(data):
    verdict = {
        "Title": "", "Color": "", "Points": [], 
        "Debt_Strategy": "", "Debt_Reasoning": "",
        "Growth_Strategy": "", "Growth_Reasoning": ""
    }
    
    # Extract Metrics
    z = data["Altman Z-Score"]
    sloan = data.get("Sloan Ratio %", 0)
    roic = data["ROIC"]
    wacc = data["WACC"]
    ocf = data["OCF Ratio"]
    int_cov = data["Interest Coverage"]
    sgr = data.get("SGR %", 0)
    act_growth = data.get("Sales Growth %", 0)
    ccc = data.get("CCC (Days)", 0)
    
    # --- 1. EXECUTIVE SUMMARY (RISK PROFILE) ---
    if z < 1.8:
        verdict["Title"] = "CRITICAL DISTRESS"
        verdict["Color"] = "red"
        verdict["Points"].append("❌ **Solvency Crisis:** Z-Score is in the distress zone (< 1.8). Bankruptcy risk is significant.")
    elif z > 3:
        verdict["Title"] = "STRONG HEALTH"
        verdict["Color"] = "green"
        verdict["Points"].append("✅ **Solvency:** Robust balance sheet (Z > 3). High capacity to absorb shocks.")
    else:
        verdict["Title"] = "CAUTION REQUIRED"
        verdict["Color"] = "orange"
        verdict["Points"].append("⚠️ **Solvency:** Grey Zone (1.8 - 3.0). One bad quarter could trigger credit downgrades.")

    # Earnings Quality Check
    if abs(sloan) > 10:
        verdict["Points"].append(f"❌ **Quality Red Flag:** Sloan Ratio is high ({sloan}%). Profits are driven by accounting adjustments (accruals), not cash.")
    else:
        verdict["Points"].append("✅ **Quality:** Earnings are high-quality and cash-backed.")

    # --- 2. DEBT STRATEGY LOGIC (The "Why") ---
    is_cash_rich = ocf > 1.0 or int_cov > 3.0
    is_asset_rich = z > 1.8
    
    if is_cash_rich and is_asset_rich:
        verdict["Debt_Strategy"] = "**Debt Sculpting**"
        verdict["Debt_Reasoning"] = (
            "**Why:** You have strong assets and reliable cash flow. "
            "Instead of flat repayments, align debt service with project cash inflows to maximize tax shields and free up capital for R&D."
        )
    elif is_cash_rich and not is_asset_rich:
        verdict["Debt_Strategy"] = "**Debt Avalanche**"
        verdict["Debt_Reasoning"] = (
            "**Why:** You have cash but your asset base is weak (solvency risk). "
            "Use your cash surplus to aggressively pay off the highest-interest debt first. This reduces WACC and improves your Z-Score quickly."
        )
    elif not is_cash_rich and is_asset_rich:
        verdict["Debt_Strategy"] = "**Debt Sizing**"
        verdict["Debt_Reasoning"] = (
            "**Why:** You have valuable assets (collateral) but are facing a liquidity crunch. "
            "Do not pay off debt aggressively. Instead, refinance to extend maturity (Debt Sizing) using your strong asset base as security."
        )
    else:
        verdict["Debt_Strategy"] = "**Debt Snowball**"
        verdict["Debt_Reasoning"] = (
            "**Why:** Critical Condition. You lack both cash and asset strength. "
            "Focus on psychological wins: Pay off the smallest loan balances first to free up line items and build momentum. Survival is the only goal."
        )

    # --- 3. GROWTH STRATEGY LOGIC (The "Why") ---
    growth_gap = act_growth - sgr
    
    if growth_gap > 5:
        verdict["Growth_Strategy"] = "**Control Overheating (Cash Burn)**"
        verdict["Growth_Reasoning"] = (
            f"**Why:** You are growing at {act_growth}% but your internal capital only supports {sgr}%. "
            "You are burning cash to fuel sales. **Action:** Raise external equity immediately or deliberately slow down sales to avoid a liquidity crisis."
        )
    elif growth_gap < -5:
        verdict["Growth_Strategy"] = "**Unlock Lazy Capital**"
        verdict["Growth_Reasoning"] = (
            f"**Why:** Your capacity to grow ({sgr}%) exceeds actual growth ({act_growth}%). "
            "You are hoarding inefficient capital. **Action:** Initiate a stock buyback, increase dividends, or acquire a competitor to utilize this slack."
        )
    else:
        verdict["Growth_Strategy"] = "**Balanced & Sustainable**"
        verdict["Growth_Reasoning"] = (
            "**Why:** Your sales growth is perfectly funded by your internal profits (Retained Earnings). "
            "No need for risky external debt or dilutive equity raising."
        )

    return verdict
# 3. DASHBOARD UI
# ======================================================
st.set_page_config(page_title="AI CFO Command Center", layout="wide", page_icon="🏢")

# --- SIDEBAR ---
with st.sidebar:
    st.header("Project Logic")
    st.info("**Explainable AI:** Uses Forensic Heuristics (Montier/Altman) to generate decisions.")
    if st.button("⚠️ Clear Data Cache"):
        st.cache_data.clear()

st.title("🏢 AI CFO Command Center")
st.markdown("Automated Forensic Auditing & Strategic Planning")

c1, c2 = st.columns([1, 2])
with c1:
    target_ticker = st.text_input("YOUR FIRM (Ticker):", "TCS.NS")
with c2:
    peer_tickers = st.text_input("PEER FIRMS (Comma separated):", "INFY.NS, WIPRO.NS, HCLTECH.NS")

if st.button("🚀 Run AI Analysis", type="primary"):
    
    # FETCH DATA
    with st.spinner(f"AI is auditing {target_ticker}..."):
        main_data = calculate_advanced_metrics(target_ticker.strip())
        
    peers = [p.strip() for p in peer_tickers.split(",") if p.strip()]
    peer_data_list = []
    for p in peers:
        d = calculate_advanced_metrics(p)
        if d: peer_data_list.append(d)
    
    if main_data:
        # Generate AI Narrative
        ai_verdict = generate_ai_prescription(main_data)
        
        # --- TABS ---
        # tab1, tab2, tab3, tab4 = st.tabs(["🤖 Virtual CFO Verdict", "🛡️ Integrity & Stress", "💰 Profitability", "⚔️ Peer Comparison"])
       
        # --- TABS (MAIN NAVIGATION) ---
        tab_exec, tab3, tab4 = st.tabs([
            "🧠 Executive Command Center",
            # "🛡️ Integrity & Stress",
            "💰 Profitability",
            "⚔️ Peer Comparison"
        ])

        with tab_exec:
            # ==================================================
            # SECTION 1: CEO SIGNAL SNAPSHOT (Top – Board View)
            # ==================================================
            st.subheader("📊 CEO Snapshot: 6 Strategic Signals")

            c1, c2, c3, c4, c5, c6 = st.columns(6)

            # (Paste your 6 metric blocks here: Z, F, M, C, Sloan, Growth Gap)
            # EXACTLY as they already exist# 1. Z-Score
            z = main_data["Altman Z-Score"]

            if z < 1.8:
                label = "Distress Zone"
                delta_color = "inverse"
            elif z < 3.0:
                label = "Grey Zone"
                delta_color = "off"
            else:
                label = "Safe Zone"
                delta_color = "normal"

            c1.metric(
                "1. Solvency (Altman Z)",
                round(z, 2),
                delta=label,
                delta_color=delta_color
            )
            
            # 2. F-Score
            f = main_data["Piotroski F-Score"]
            if f >= 7:
                label = "Strong Fundamentals"
                delta_color = "normal"
            elif f >= 4:
                label = "Average Fundamentals"
                delta_color = "off"
            else:
                label = "Weak Fundamentals"
                delta_color = "inverse"

            c2.metric(
                "2. Quality (Piotroski F-Score)",
                f"{f}/9",
                delta=label,
                delta_color=delta_color
            )
            
            # 3. M-Score
            m = main_data["Beneish M-Score"]

            if m > -1.78:
                label = "Manipulation Likely"
                delta_color = "inverse"
            else:
                label = "No Strong Signal"
                delta_color = "normal"

            c3.metric(
                "3. Fraud Risk (Beneish M)",
                round(m, 2),
                delta=label,
                delta_color=delta_color
            )


            # 4. C-Score
            c = main_data["Montier C-Score"]

            if c >= 5:
                label = "High Red Flags"
                delta_color = "inverse"
            elif c >= 3:
                label = "Moderate Risk"
                delta_color = "off"
            else:
                label = "Low Accounting Risk"
                delta_color = "normal"

            c4.metric(
                "4. Accounting Risk (Montier C)",
                f"{c}/6",
                delta=label,
                delta_color=delta_color
            )


            # 5. Sloan Ratio
            s = main_data["Sloan Ratio %"]

            if abs(s) < 5:
                label = "High Quality Earnings"
                delta_color = "normal"
            elif abs(s) < 10:
                label = "Moderate Accruals"
                delta_color = "off"
            else:
                label = "Low Quality Earnings"
                delta_color = "inverse"

            c5.metric(
                "5. Accrual Quality (Sloan)",
                f"{round(s,2)}%",
                delta=label,
                delta_color=delta_color
            )


            # 6. Growth Gap
            gap = main_data["Sales Growth %"] - main_data["SGR %"]

            if gap > 0:
                label = "Above SGR (Debt/Equity Dependence)"
                delta_color = "inverse"
            else:
                label = "Within Sustainable Growth"
                delta_color = "normal"

            c6.metric(
                "6. Growth Sustainability Gap",
                f"{round(gap,1)}%",
                delta=label,
                delta_color=delta_color
            )

            st.divider()

            # ==================================================
            # SECTION 2: Z-SCORE DEEP DIVE (Explainability)
            # ==================================================
            st.subheader("🔍 Altman Z-Score Component Breakdown")

            # (Paste your Z-score X1–X5 metrics + waterfall here)
            # --- Z-SCORE DEEP DIVE ---
            # st.subheader("🔍 Altman Z-Score Component Breakdown")
            st.caption(
                f"Why is your score {round(z,2)}? "
                "Analyzing the 5 drivers ($Z = 1.2X_1 + 1.4X_2 + 3.3X_3 + 0.6X_4 + 1.0X_5$)"
            )

            # Safe extraction (DO NOT change variable names)
            x1 = float(main_data.get("Z_X1", 0))
            x2 = float(main_data.get("Z_X2", 0))
            x3 = float(main_data.get("Z_X3", 0))
            x4 = float(main_data.get("Z_X4", 0))
            x5 = float(main_data.get("Z_X5", 0))

            z1, z2, z3, z4, z5 = st.columns(5)

            z1.metric(
                "X1: Liquidity",
                round(x1, 3),
                help="Working Capital / Total Assets. Ability to pay short-term debt."
            )
            z2.metric(
                "X2: Savings",
                round(x2, 3),
                help="Retained Earnings / Total Assets. History of profitability."
            )
            z3.metric(
                "X3: Efficiency",
                round(x3, 3),
                help="EBIT / Total Assets. Core operational performance."
            )
            z4.metric(
                "X4: Market Conf.",
                round(x4, 3),
                help="Market Cap / Liabilities. How much the market trusts you."
            )
            z5.metric(
                "X5: Asset Turn",
                round(x5, 3),
                help="Sales / Total Assets. How hard your assets work."
            )

            # Visualization of Contribution
            contributions = {
                "Liquidity (1.2×X1)": 1.2 * x1,
                "Savings (1.4×X2)": 1.4 * x2,
                "Operations (3.3×X3)": 3.3 * x3,
                "Leverage (0.6×X4)": 0.6 * x4,
                "Turnover (1.0×X5)": 1.0 * x5
            }

            total_z = sum(contributions.values())

            # Waterfall Chart for Z-Score
            fig_z = go.Figure(go.Waterfall(
                orientation="v",
                measure=["relative"] * len(contributions) + ["total"],
                x=list(contributions.keys()) + ["Total Z-Score"],
                y=list(contributions.values()) + [total_z],
                connector={"line": {"color": "rgb(63, 63, 63)"}},
                totals={"marker": {"color": "#00cc96"}}
            ))

            fig_z.update_layout(
                title="What is Driving Your Solvency Score?",
                yaxis_title="Z-Score Contribution",
                showlegend=False
            )

            st.plotly_chart(fig_z, use_container_width=True)   

            st.divider()

            # ==================================================
            # SECTION 3: VIRTUAL CFO VERDICT (Prescriptive)
            # ==================================================
            st.subheader(f"🤖 Virtual CFO Report: {ai_verdict['Title']}")

            if ai_verdict["Color"] == "green":
                st.success("\n".join(ai_verdict["Points"]))
            elif ai_verdict["Color"] == "red":
                st.error("\n".join(ai_verdict["Points"]))
            else:
                st.warning("\n".join(ai_verdict["Points"]))

            st.divider()

            # Debt & Growth Strategy
            c1, c2 = st.columns(2)
            with c1:
                st.markdown(f"### 💳 {ai_verdict['Debt_Strategy']}")
                st.info(ai_verdict["Debt_Reasoning"])
            with c2:
                st.markdown(f"### 📈 {ai_verdict['Growth_Strategy']}")
                st.info(ai_verdict["Growth_Reasoning"])


            # 3. Efficiency Check
            st.divider()
            st.subheader("⚡ Operational Efficiency Check")
            c3, c4 = st.columns(2)
            
            with c3:
                st.metric("Cash Conversion Cycle", f"{main_data['CCC (Days)']} Days")
                if main_data['CCC (Days)'] > 120:
                    st.warning("⚠️ **Inefficient:** Cash is trapped in operations too long.")
                else:
                    st.success("✅ **Efficient:** Cash moves fast from Inventory to Bank.")
            
            with c4:
                spread = main_data['ROIC'] - main_data['WACC']
                st.metric("Value Spread (ROIC - WACC)", f"{round(spread, 2)}%")
                if spread > 0:
                    st.success("✅ **Value Creator:** Earning more than cost of capital.")
                else:
                    st.error("❌ **Value Destroyer:** Burning shareholder value.")

            # 4. Radar Chart
            st.divider()
            categories = ['Solvency (Z)', 'Quality (F)', 'Value (ROIC)', 'Growth (SGR)', 'Liquidity (OCF)']
            z_norm = min(max(main_data["Altman Z-Score"] * 10, 0), 100)
            f_norm = main_data["Piotroski F-Score"] * 11
            roic_norm = min(max(main_data["ROIC"] * 2, 0), 100)
            sgr_norm = min(max(main_data.get("SGR %", 0) * 3, 0), 100)
            ocf_norm = min(main_data["OCF Ratio"] * 20, 100)
            
            fig = go.Figure(data=go.Scatterpolar(
                r=[z_norm, f_norm, roic_norm, sgr_norm, ocf_norm], 
                theta=categories, fill='toself', name=target_ticker
            ))
            fig.update_layout(polar=dict(radialaxis=dict(visible=True, range=[0, 100])), showlegend=False, title="360° Financial Radar")
            st.plotly_chart(fig, use_container_width=True)

            # with tab2:
            st.divider()
            st.subheader("⚡ Operational Efficiency Check")
            st.subheader("🛡️ Forensic Integrity & Quality Checks")
    
            # --- ROW 1: EARNINGS QUALITY (Sloan & Beneish) ---
            c1, c2 = st.columns(2)
            
            with c1:
                # SLOAN RATIO (ACCRUALS)
                # Theory: Earnings = Cash Flows + Accruals. 
                # High positive accruals (>10%) mean profits are "on paper" and likely to reverse.
                sr = main_data["Sloan Ratio %"]
                
                if sr > 10:
                    status = "⚠️ Risk: Aggressive Accounting"
                    color = "inverse" # Red
                    reason = "Net Income is significantly higher than Cash Flow. Profits may be artificial 'paper entries' rather than real cash."
                elif sr < -10:
                    status = "✅ Safe: Conservative Accounting"
                    color = "normal" # Green
                    reason = "Cash Flow is much higher than Net Income. The firm is collecting cash faster than it records profit (Hidden Strength)."
                elif abs(sr) < 5:
                    status = "✅ Clean: High Earnings Quality"
                    color = "normal" # Green
                    reason = "Net Income closely matches Operating Cash Flow. Profits are real and sustainable."
                else:
                    status = "🟡 Moderate: Watch Accruals"
                    color = "off" # Yellow
                    reason = "Some divergence between Profit and Cash. Monitor for rising Receivables or Inventory."

                st.metric("Sloan Ratio (Earnings Quality)", f"{sr}%", delta=status, delta_color=color)
                st.info(f"**Interpretation:** {reason}")

            with c2:
                # BENEISH M-SCORE
                # Theory: Probit model. Score > -1.78 implies high probability of manipulation.
                m = main_data["Beneish M-Score"]
                
                if m > -1.78:
                    status = "⚠️ High Manipulation Risk"
                    color = "inverse" # Red
                    reason = "The probability of earnings manipulation is statistically high. Flags found in Day Sales Outstanding (DSRI) or Gross Margin (GMI)."
                else:
                    status = "✅ Clean: No Manipulation Detected"
                    color = "normal" # Green
                    reason = "The accounting patterns do not match those of known manipulator firms. Financial statements appear reliable."

                st.metric("Beneish M-Score (Fraud Check)", m, delta=status, delta_color=color)
                st.info(f"**Interpretation:** {reason}")
            
            st.divider()
            
            # --- ROW 2: LIQUIDITY STRESS (OCF & DIR) ---
            st.subheader("💧 Liquidity & Survival Buffer")
            c3, c4 = st.columns(2)
            
            with c3:
                # OCF RATIO
                # Theory: OCF / Current Liabilities. Can we pay short-term bills with this year's cash?
                ocf = main_data["OCF Ratio"]
                
                if ocf > 1.2:
                    status = "✅ Liquid (Cash Rich)"
                    color = "normal"
                    reason = "Operating Cash Flow covers all Current Liabilities (> 1.2x). The firm is self-sufficient."
                elif ocf < 1.0:
                    status = "⚠️ Liquidity Squeeze"
                    color = "inverse"
                    reason = "Operating Cash Flow is insufficient to cover Current Liabilities (< 1.0x). Reliance on debt/refinancing likely."
                else:
                    status = "🟡 Tight Liquidity"
                    color = "off"
                    reason = "Cash flow just barely covers obligations. Little room for error."

                st.metric("Operating Cash Flow Ratio", ocf, delta=status, delta_color=color)
                st.caption(f"**Why:** {reason}")

            with c4:
                # DEFENSIVE INTERVAL RATIO (DIR)
                # Theory: (Cash + Receivables) / Daily Cash Expenses. How many days can we survive with 0 sales?
                dir_d = main_data["DIR (Days)"]
                
                if dir_d > 90:
                    status = "✅ Robust Buffer"
                    color = "normal"
                    reason = f"The firm can survive for {dir_d} days without a single rupee of new revenue. Extremely safe."
                elif dir_d < 30:
                    status = "⚠️ Critical Risk"
                    color = "inverse"
                    reason = f"Only {dir_d} days of cash buffer remaining. Any supply chain disruption could trigger default."
                else:
                    status = "🟡 Standard Buffer"
                    color = "off"
                    reason = f"The firm has {dir_d} days of runway. Typical for this industry."

                st.metric("Defensive Interval (Survival)", f"{dir_d} Days", delta=status, delta_color=color)
                st.caption(f"**Why:** {reason}")

        # === TAB 3: PROFITABILITY & WATERFALL ===
        with tab3:
            c1, c2, c3 = st.columns(3)
            c1.metric("ROIC", f"{main_data['ROIC']}%")
            c2.metric("WACC", f"{main_data['WACC']}%")
            spread = main_data['ROIC'] - main_data['WACC']
            c3.metric("Value Spread", f"{round(spread, 2)}%")

            st.divider()
            # Waterfall Chart
            rev = 100
            cogs_pct = 100 - main_data['Gross Margin %']
            gross_prof_pct = main_data['Gross Margin %']
            opex_pct = main_data['Gross Margin %'] - main_data['Operating Margin %']
            tax_int_pct = main_data['Operating Margin %'] - main_data['Net Margin %']
            
            fig = go.Figure(go.Waterfall(
                name = "P&L", orientation = "v",
                measure = ["absolute", "relative", "total", "relative", "total", "relative", "total"],
                x = ["Revenue", "COGS", "Gross Profit", "OpEx", "Op Profit", "Tax/Int", "Net Margin"],
                text = [f"{rev}%", f"-{round(cogs_pct,1)}%", f"{round(gross_prof_pct,1)}%", f"-{round(opex_pct,1)}%", f"{round(main_data['Operating Margin %'],1)}%", f"-{round(tax_int_pct,1)}%", f"{main_data['Net Margin %']}%"],
                y = [100, -cogs_pct, 0, -opex_pct, 0, -tax_int_pct, 0],
                connector = {"line":{"color":"rgb(63, 63, 63)"}},
                decreasing = {"marker":{"color":"#ef553b"}}, increasing = {"marker":{"color":"#00cc96"}}, totals = {"marker":{"color":"#00cc96"}}
            ))
            st.plotly_chart(fig, use_container_width=True)


            # === TAB 3: STRATEGIC TRENDS (ENHANCED) ===
        # with tab_trends:
            st.subheader("📈 Strategic Trends (2020–2024)")
            st.caption(
                "Understanding whether performance changes are cyclical (noise) or structural (strategy). "
                "This tab helps CXOs distinguish short-term blips from long-term signals."
            )

            # Fetch History
            hist_df = get_historical_df(target_ticker.strip())

            if hist_df is not None and not hist_df.empty:

                # ==================================================
                # 1. JAWS CHART: REVENUE VS PROFITABILITY
                # ==================================================
                st.markdown("### 1️⃣ Growth Quality – The ‘Jaws’ Chart")
                st.caption(
                    "Healthy growth requires profits to keep pace with revenues. "
                    "If revenues rise while profits stagnate or fall, the firm is consuming ‘empty calories’."
                )

                fig_jaws = go.Figure()
                fig_jaws.add_trace(go.Scatter(
                    x=hist_df.index,
                    y=hist_df["Revenue"],
                    name="Revenue",
                    mode="lines+markers",
                    line=dict(width=3)
                ))
                fig_jaws.add_trace(go.Scatter(
                    x=hist_df.index,
                    y=hist_df["Net Income"],
                    name="Net Income",
                    mode="lines+markers",
                    yaxis="y2",
                    line=dict(color="green", width=3, dash="dot")
                ))

                fig_jaws.update_layout(
                    yaxis=dict(title="Revenue"),
                    yaxis2=dict(title="Net Income", overlaying="y", side="right"),
                    hovermode="x unified",
                    height=400
                )
                st.plotly_chart(fig_jaws, use_container_width=True)

                st.divider()

                # ==================================================
                # 2. MARGIN & EFFICIENCY TRENDS
                # ==================================================
                c1, c2 = st.columns(2)

                with c1:
                    st.markdown("### 2️⃣ Margin Resilience")
                    st.caption(
                        "Persistent margin decline signals competitive pressure, cost inflation, "
                        "or weakening pricing power."
                    )

                    fig_margin = go.Figure()
                    fig_margin.add_trace(go.Scatter(
                        x=hist_df.index,
                        y=hist_df["Operating Margin %"],
                        name="Operating Margin %",
                        line=dict(color="orange", width=3)
                    ))
                    fig_margin.add_trace(go.Scatter(
                        x=hist_df.index,
                        y=hist_df["Net Margin %"],
                        name="Net Margin %",
                        line=dict(color="green", width=3)
                    ))
                    fig_margin.update_layout(
                        yaxis_title="Margin (%)",
                        height=350
                    )
                    st.plotly_chart(fig_margin, use_container_width=True)

                with c2:
                    st.markdown("### 3️⃣ Efficiency Trend (Asset Turnover)")
                    st.caption(
                        "Improving asset turnover indicates better utilization of capital. "
                        "Flat or declining turnover suggests inefficiency or over-investment."
                    )

                    fig_eff = go.Figure()
                    fig_eff.add_trace(go.Scatter(
                        x=hist_df.index,
                        y=hist_df["Asset Turnover"],
                        name="Asset Turnover",
                        mode="lines+markers",
                        line=dict(color="#636efa", width=3)
                    ))
                    fig_eff.update_layout(
                        yaxis_title="Times",
                        height=350
                    )
                    st.plotly_chart(fig_eff, use_container_width=True)

                st.divider()

                # ==================================================
                # 3. CAPITAL STRUCTURE & FUNDING RISK
                # ==================================================
                st.markdown("### 4️⃣ Capital Structure & Leverage Path")
                st.caption(
                    "This view shows whether growth is being funded through internal strength "
                    "(cash flows) or increasing leverage."
                )

                fig_lev = go.Figure()
                fig_lev.add_trace(go.Bar(
                    x=hist_df.index,
                    y=hist_df["Total Debt"],
                    name="Total Debt",
                    marker_color="red"
                ))
                fig_lev.add_trace(go.Scatter(
                    x=hist_df.index,
                    y=hist_df["Debt-to-Equity"],
                    name="Debt-to-Equity",
                    yaxis="y2",
                    line=dict(color="blue", width=3)
                ))

                fig_lev.update_layout(
                    yaxis=dict(title="Total Debt"),
                    yaxis2=dict(title="Debt-to-Equity", overlaying="y", side="right"),
                    hovermode="x unified",
                    height=350
                )
                st.plotly_chart(fig_lev, use_container_width=True)

                st.divider()

                # ==================================================
                # 4. SOLVENCY BUFFER (BANKER VIEW)
                # ==================================================
                st.markdown("### 5️⃣ Solvency Buffer – Interest Coverage Trend")
                st.caption(
                    "Interest coverage reflects the firm’s ability to service debt safely. "
                    "Banks typically prefer coverage above 3×."
                )

                fig_cov = go.Figure()
                fig_cov.add_trace(go.Bar(
                    x=hist_df.index,
                    y=hist_df["Interest Coverage"],
                    name="Interest Coverage",
                    marker_color="#00cc96"
                ))
                fig_cov.add_shape(
                    type="line",
                    x0=hist_df.index.min(),
                    y0=3,
                    x1=hist_df.index.max(),
                    y1=3,
                    line=dict(color="red", dash="dash", width=2)
                )
                fig_cov.update_layout(
                    yaxis_title="Times",
                    height=300
                )
                st.plotly_chart(fig_cov, use_container_width=True)

                st.info(
                    "ℹ️ **Interpretation:** Coverage consistently below 3× signals rising refinancing "
                    "and default risk, especially during downturns."
                )

                st.divider()

                # ==================================================
                # 5. AUTOMATED STRATEGIC INSIGHTS (EXECUTIVE SUMMARY)
                # ==================================================
                st.markdown("### 🧠 Automated Strategic Signals")

                insights = []

                if hist_df["Operating Margin %"].iloc[-1] < hist_df["Operating Margin %"].iloc[0]:
                    insights.append("📉 Operating margins have structurally declined over the period.")

                if hist_df["Total Debt"].iloc[-1] > hist_df["Total Debt"].iloc[0]:
                    insights.append("⚠️ Total debt has increased over time, indicating higher leverage dependence.")

                if hist_df["Asset Turnover"].iloc[-1] > hist_df["Asset Turnover"].iloc[0]:
                    insights.append("✅ Asset utilization efficiency has improved.")

                if len(insights) == 0:
                    insights.append("🟢 No major structural red flags detected across the observed period.")

                for i in insights:
                    st.write(i)

            else:
                st.warning("⚠️ Could not retrieve sufficient historical data for strategic trend analysis.")


        # === TAB 4: PEER COMPARISON ===
        with tab4:
            df_compare = pd.DataFrame([main_data] + peer_data_list)
            st.dataframe(df_compare[["Ticker", "Altman Z-Score", "ROIC", "Sloan Ratio %", "WACC"]].style.highlight_max(axis=0, color='#90ee90', subset=["Altman Z-Score", "ROIC"]), use_container_width=True)
            
            c1, c2 = st.columns(2)
            with c1:
                st.markdown("### 🏛️ Solvency (Z-Score)")
                st.bar_chart(df_compare.set_index("Ticker")["Altman Z-Score"])
            with c2:
                st.markdown("### 🚀 Efficiency (ROIC)")
                st.bar_chart(df_compare.set_index("Ticker")["ROIC"])

    else:
        st.error("Could not fetch data.")



