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
    ni_prev = get_val(is_, ["Net Income", "Net Income Common Stockholders"], t_1)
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
    curr_liab = get_val(bs, ["Current Liabilities"], t)
    curr_assets = get_val(bs, ["Current Assets"], t)
    
    wc = get_val(bs, ["Working Capital"], t)
    if wc == 0: wc = curr_assets - curr_liab

    # Cash Flow
    cfo = get_val(cf, ["Operating Cash Flow", "Total Cash From Operating Activities"], t)
    capex = abs(get_val(cf, ["Capital Expenditure"], t))
    fcf = cfo - capex

    # --- SCORES ---
    # Piotroski F-Score
    f_score = 0
    if ni > 0: f_score += 1
    if cfo > 0: f_score += 1
    if total_assets and (ni / total_assets) > (ni_prev / total_assets_prev): f_score += 1
    if cfo > ni: f_score += 1
    lt_debt = get_val(bs, ["Long Term Debt"], t)
    lt_debt_prev = get_val(bs, ["Long Term Debt"], t_1)
    if lt_debt < lt_debt_prev: f_score += 1
    curr_ratio = curr_assets / curr_liab if curr_liab else 0
    curr_ratio_prev = get_val(bs, ["Current Assets"], t_1) / get_val(bs, ["Current Liabilities"], t_1)
    if curr_ratio > curr_ratio_prev: f_score += 1
    shares = get_val(bs, ["Share Issued"], t)
    shares_prev = get_val(bs, ["Share Issued"], t_1)
    if shares <= shares_prev: f_score += 1
    gm = (sales - cogs) / sales if sales else 0
    gm_prev = (sales_prev - cogs_prev) / sales_prev if sales_prev else 0
    if gm > gm_prev: f_score += 1
    asset_turn = sales / total_assets if total_assets else 0
    asset_turn_prev = sales_prev / total_assets_prev if total_assets_prev else 0
    if asset_turn > asset_turn_prev: f_score += 1

    # Beneish M-Score
    rec = receivables
    rec_prev = get_val(bs, ["Receivables"], t_1)
    dsri = (rec / sales) / (rec_prev / sales_prev) if sales_prev and rec_prev else 1.0
    gmi = gm_prev / gm if gm else 1.0
    ppe = get_val(bs, ["Net PPE", "Net Tangible Assets"], t)
    aqi = 1 - ((curr_assets + ppe) / total_assets) if total_assets else 1.0
    sgi = sales / sales_prev if sales_prev else 1.0
    m_score = -4.84 + 0.92*dsri + 0.528*gmi + 0.404*aqi + 0.892*sgi

    # Altman Z-Score
    re = get_val(bs, ["Retained Earnings"], t)
    z_score = 0
    if total_assets > 0 and total_liab > 0:
        x4_raw = mkt_cap / total_liab
        x4_raw = min(x4_raw, 20) 
        z_score = (1.2*(wc/total_assets) + 1.4*(re/total_assets) + 3.3*(op_income/total_assets) + 0.6*x4_raw + 1.0*(sales/total_assets))
    if z_score > 20: z_score = 0.0

    # Metrics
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
    weight_eq = mkt_cap / total_cap if total_cap > 0 else 0
    weight_debt = total_debt / total_cap if total_cap > 0 else 0
    wacc = ((weight_eq * cost_equity) + (weight_debt * cost_debt_after_tax)) * 100

    avg_assets = (total_assets + total_assets_prev) / 2
    sloan_ratio = ((ni - cfo) / avg_assets) * 100 if avg_assets else 0
    ocf_ratio = cfo / curr_liab if curr_liab else 0
    opex = (sales - cogs) - op_income
    daily_cash_exp = (cogs + opex) / 365 if (cogs + opex) > 0 else 0
    dir_days = (cash + receivables) / daily_cash_exp if daily_cash_exp else 0
    
    int_coverage = op_income / interest if interest > 0 else 999
    # --- NEW: STRATEGIC METRICS (SGR & CCC) ---
    # 1. Sustainable Growth Rate (SGR) = ROE * (1 - Dividend Payout)
    # If dividend info missing, assume 0 payout (Retention = 1)
    div_payout = 0.0
    try:
        div_share = stock.info.get('dividendRate', 0)
        eps = stock.info.get('trailingEps', 1)
        if eps > 0: div_payout = div_share / eps
    except:
        div_payout = 0.0
    
    retention_ratio = 1 - div_payout
    sgr = ((ni / total_equity) * retention_ratio) * 100 if total_equity else 0
    
    # Actual Sales Growth (YoY)
    sales_growth = ((sales - sales_prev) / sales_prev) * 100 if sales_prev else 0

    # 2. Cash Conversion Cycle (CCC)
    # Days Inventory Outstanding (DIO)
    dio = (get_val(bs, ["Inventory"], t) / cogs) * 365 if cogs else 0
    # Days Sales Outstanding (DSO)
    dso = (receivables / sales) * 365 if sales else 0
    # Days Payables Outstanding (DPO)
    payables = get_val(bs, ["Accounts Payable", "Payables"], t)
    dpo = (payables / cogs) * 365 if cogs else 0
    
    ccc = dio + dso - dpo
    
    return {
        "Ticker": ticker,
        "Piotroski F-Score": int(f_score),
        "Altman Z-Score": round(z_score, 2),
        "Beneish M-Score": round(m_score, 2),
        "Sloan Ratio %": round(sloan_ratio, 2),
        "OCF Ratio": round(ocf_ratio, 2),
        "DIR (Days)": round(dir_days, 1),
        "WACC": round(wacc, 2),
        "ROIC": round(roic, 2),
        "Interest Coverage": round(int_coverage, 2),
        "Debt-to-Equity": round(total_debt / total_equity if total_equity else 0, 2),
        "Gross Margin %": round(gm*100, 2),
        "Operating Margin %": round((op_income/sales)*100 if sales else 0, 2),
        "Net Margin %": round((ni/sales)*100 if sales else 0, 2),
        "EBITDA Margin %": round((ebitda/sales)*100 if sales else 0, 2),
        "FCF Margin %": round((fcf/sales)*100 if sales else 0, 2),
        "SGR %": round(sgr, 2),
        "Sales Growth %": round(sales_growth, 2),
        "CCC (Days)": round(ccc, 1),
        "DIO (Inventory Days)": round(dio, 1),
        "DSO (Receivable Days)": round(dso, 1),
        "DPO (Payable Days)": round(dpo, 1),
        "Retention Ratio": round(retention_ratio, 2)
    }

# ======================================================
# # 2. AI PRESCRIPTION ENGINE
# def generate_ai_prescription(data):
#     verdict = {"Title": "", "Color": "", "Points": [], "Debt_Strategy": "", "Growth_Strategy": ""}
    
#     z = data["Altman Z-Score"]
#     sloan = data.get("Sloan Ratio %", 0) # Use .get to avoid errors if key missing
#     roic = data["ROIC"]
#     wacc = data["WACC"]
#     sgr = data.get("SGR %", 0)
#     act_growth = data.get("Sales Growth %", 0)
#     ccc = data.get("CCC (Days)", 0)
    
#     # 1. SOLVENCY (Existing)
#     if z < 1.8:
#         verdict["Title"] = "CRITICAL DISTRESS"
#         verdict["Color"] = "red"
#         verdict["Points"].append("❌ **Solvency:** Bankruptcy risk is high (Z < 1.8). Action: Liquidate non-core assets.")
#     elif z > 3:
#         verdict["Title"] = "STRONG HEALTH"
#         verdict["Color"] = "green"
#         verdict["Points"].append("✅ **Solvency:** Balance sheet is robust. Capacity to take on more leverage.")
#     else:
#         verdict["Title"] = "CAUTION REQUIRED"
#         verdict["Color"] = "orange"
#         verdict["Points"].append("⚠️ **Solvency:** Firm is in the Grey Zone. Avoid new debt.")

#     # 2. STRATEGIC GROWTH (New!)
#     growth_gap = act_growth - sgr
#     if growth_gap > 2:
#         verdict["Growth_Strategy"] = "**Overheating (Cash Burn)**"
#         verdict["Points"].append(f"⚠️ **Growth Risk:** Growing ({act_growth}%) faster than SGR ({sgr}%). You are burning cash. Need external funding soon.")
#     elif growth_gap < -2:
#         verdict["Growth_Strategy"] = "**Lazy Capital (Undertrading)**"
#         verdict["Points"].append(f"⚠️ **Growth Risk:** Growing ({act_growth}%) slower than SGR ({sgr}%). Cash is piling up. Increase dividends or acquire rivals.")
#     else:
#         verdict["Growth_Strategy"] = "**Balanced Growth**"
#         verdict["Points"].append(f"✅ **Growth:** Sales growth is perfectly funded by internal profits.")

#     # 3. OPERATIONAL EFFICIENCY (New!)
#     if ccc > 120:
#         verdict["Points"].append(f"❌ **Efficiency:** Cash Conversion Cycle is too long ({ccc} days). Cash is trapped in Operations.")
#     elif ccc < 0:
#         verdict["Points"].append(f"✅ **Efficiency:** Negative CCC ({ccc} days). Suppliers are funding your operations (Great!).")
#     else:
#         verdict["Points"].append(f"ℹ️ **Efficiency:** Standard cycle of {ccc} days.")

#     # 4. VALUE CREATION (Existing)
#     if roic > wacc:
#         verdict["Points"].append(f"✅ **Value:** ROIC > WACC. Creating shareholder value.")
#     else:
#         verdict["Points"].append(f"❌ **Value:** ROIC < WACC. Destroying value. Stop expansion.")

#     return verdict
# # ======================================================
# def generate_ai_prescription(data):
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
        tab1, tab2, tab3, tab4 = st.tabs(["🤖 Virtual CFO Verdict", "🛡️ Integrity & Stress", "💰 Profitability", "⚔️ Peer Comparison"])
        
        # # === TAB 1: AI CFO VERDICT ===
        # with tab1:
        #     st.subheader(f"Executive Summary: {ai_verdict['Title']}")
        #     if ai_verdict["Color"] == "green": st.success("\n".join(ai_verdict["Points"]))
        #     elif ai_verdict["Color"] == "red": st.error("\n".join(ai_verdict["Points"]))
        #     else: st.warning("\n".join(ai_verdict["Points"]))
            
        #     c1, c2 = st.columns([1, 1])
        #     with c1:
        #         st.info(f"**Strategic Prescription:**\n\n{ai_verdict['Debt_Strategy']}")
            
        #     with c2:
        #         # RADAR CHART
        #         categories = ['Solvency (Z)', 'Quality (F)', 'Value (ROIC)', 'Safety (DIR)', 'Liquidity (OCF)']
        #         z_norm = min(max(main_data["Altman Z-Score"] * 10, 0), 100)
        #         f_norm = main_data["Piotroski F-Score"] * 11
        #         roic_norm = min(max(main_data["ROIC"] * 2, 0), 100)
        #         dir_norm = min(main_data["DIR (Days)"] / 3, 100)
        #         ocf_norm = min(main_data["OCF Ratio"] * 20, 100)
                
        #         fig = go.Figure(data=go.Scatterpolar(r=[z_norm, f_norm, roic_norm, dir_norm, ocf_norm], theta=categories, fill='toself', name=target_ticker))
        #         fig.update_layout(polar=dict(radialaxis=dict(visible=True, range=[0, 100])), showlegend=False, title="360° Financial Radar")
        #         st.plotly_chart(fig, use_container_width=True)
        # === TAB 1: AI CFO VERDICT ===
        # === TAB 1: AI CFO VERDICT ===
        with tab1:
            st.subheader(f"🤖 Virtual CFO Report: {ai_verdict['Title']}")
            
            # 1. Situation Analysis
            if ai_verdict["Color"] == "green": st.success("\n".join(ai_verdict["Points"]))
            elif ai_verdict["Color"] == "red": st.error("\n".join(ai_verdict["Points"]))
            else: st.warning("\n".join(ai_verdict["Points"]))
            
            st.divider()
            
            # 2. Strategic Roadmap (With Reasoning)
            st.subheader("🎯 Strategic Roadmap")
            
            c1, c2 = st.columns(2)
            
            # Debt Strategy Card
            with c1:
                st.markdown(f"### 💳 {ai_verdict['Debt_Strategy']}")
                st.caption("Recommended Capital Structure Action")
                st.info(ai_verdict['Debt_Reasoning'])  # <--- SHOWS THE REASONING
            
            # Growth Strategy Card
            with c2:
                st.markdown(f"### 📈 {ai_verdict['Growth_Strategy']}")
                st.caption("Recommended Growth vs. Efficiency Balance")
                st.info(ai_verdict['Growth_Reasoning']) # <--- SHOWS THE REASONING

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
        # === TAB 2: INTEGRITY & STRESS ===
        with tab2:
            c1, c2, c3 = st.columns(3)
            with c1:
                sr = main_data["Sloan Ratio %"]
                st.metric("Sloan Ratio", f"{sr}%")
                if abs(sr) < 5: st.success("Clean")
                elif abs(sr) > 10: st.error("Risk")
                else: st.warning("Moderate")
            with c2:
                z = main_data["Altman Z-Score"]
                st.metric("Altman Z-Score", z)
                if z < 1.8: st.error("Distress")
                elif z > 3: st.success("Safe")
                else: st.warning("Grey Zone")
            with c3:
                m = main_data["Beneish M-Score"]
                st.metric("Beneish M-Score", m)
                if m > -1.78: st.error("Manipulation")
                else: st.success("Clean")
            
            st.divider()
            c4, c5 = st.columns(2)
            c4.metric("Liquidity (OCF Ratio)", main_data["OCF Ratio"])
            c5.metric("Survival Buffer (DIR)", f"{main_data['DIR (Days)']} Days")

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