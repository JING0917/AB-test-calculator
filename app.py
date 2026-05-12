import streamlit as st
import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.proportion import proportions_ztest, proportion_confint
from statsmodels.stats.power import NormalIndPower, TTestIndPower
import io

st.set_page_config(page_title="AB测试工具", page_icon="🧪", layout="wide")

# ── CSS ──────────────────────────────────────────────────
st.markdown("""
<style>
    .metric-box {
        background: #f0f2f6; border-radius: 12px; padding: 20px;
        text-align: center; margin: 8px 0;
    }
    .metric-box .value { font-size: 28px; font-weight: 700; color: #1f2937; }
    .metric-box .label { font-size: 13px; color: #6b7280; margin-top: 4px; }
    .sig-yes { color: #059669; font-weight: 700; }
    .sig-no  { color: #dc2626; font-weight: 700; }
    .result-card { border-radius: 12px; padding: 24px; margin: 16px 0; }
    .result-card.green { background: #ecfdf5; border: 1px solid #a7f3d0; }
    .result-card.red   { background: #fef2f2; border: 1px solid #fecaca; }
</style>
""", unsafe_allow_html=True)

st.title("🧪 AB测试 — 样本量计算 & 实验评估")
st.caption("事前规划 + 事后评估，一站式工具")

tab1, tab2, tab3 = st.tabs(["📐 事前规划", "📊 事后评估", "📖 指标口径"])

# ═══════════════════════════════════════════════════════════
# TAB 1: 事前规划
# ═══════════════════════════════════════════════════════════
with tab1:
    metric_type = st.radio("指标类型", ["概率类（CTR / 转化率 / 留存率）", "均值类（人均订单 / 人均金额 / 时长）"], horizontal=True)
    is_prop = "概率" in metric_type

    col1, col2, col3 = st.columns(3)

    if is_prop:
        with col1:
            p1 = st.number_input("基线率 p1 (%)", min_value=0.01, max_value=99.9, value=5.0, step=0.1, help="对照组当前指标值，如当前CTR=5%")
            p1_val = p1 / 100
        with col2:
            lift_type = st.radio("提升方式", ["相对提升", "绝对提升"], horizontal=True, key="prop_lift")
            if lift_type == "相对提升":
                lift = st.number_input("最小可检测相对提升 (%)", min_value=1.0, max_value=500.0, value=10.0, step=1.0, help="想检测到的最小效果，如+10%")
                p2_val = p1_val * (1 + lift / 100)
            else:
                abs_lift = st.number_input("最小可检测绝对提升 (pp)", min_value=0.1, max_value=50.0, value=1.0, step=0.1, help="如CTR从5%→6%即+1pp")
                p2_val = p1_val + abs_lift / 100
        with col3:
            alpha = st.number_input("显著性水平 α", min_value=0.01, max_value=0.20, value=0.05, step=0.01, help="默认0.05，严格用0.01")
            power = st.number_input("检验力 1-β", min_value=0.50, max_value=0.99, value=0.80, step=0.05, help="默认0.80，严格用0.90")

        # Cohen's h effect size for proportions
        effect = 2 * np.arcsin(np.sqrt(p2_val)) - 2 * np.arcsin(np.sqrt(p1_val))
        n_per_group = NormalIndPower().solve_power(effect_size=effect, alpha=alpha, power=power, ratio=1.0, alternative='two-sided')
        n_per_group = int(np.ceil(n_per_group))
        total_needed = n_per_group * 2

    else:
        with col1:
            sd = st.number_input("标准差 σ", min_value=0.1, value=10.0, step=0.5, help="历史数据的标准差，从你的数据库中计算")
        with col2:
            delta = st.number_input("最小可检测绝对差值 δ", min_value=0.01, value=1.0, step=0.1, help="想检测到的最小均值差异")
        with col3:
            alpha = st.number_input("显著性水平 α", min_value=0.01, max_value=0.20, value=0.05, step=0.01)
            power = st.number_input("检验力 1-β", min_value=0.50, max_value=0.99, value=0.80, step=0.05)

        effect = delta / sd
        n_per_group = TTestIndPower().solve_power(effect_size=effect, alpha=alpha, power=power, ratio=1.0, alternative='two-sided')
        n_per_group = int(np.ceil(n_per_group))
        total_needed = n_per_group * 2

    st.divider()

    # ── 样本量结果 ──
    effect_label = "Cohen's h" if is_prop else "Cohen's d"
    c1, c2, c3 = st.columns(3)
    with c1:
        st.markdown(f'<div class="metric-box"><div class="value">{n_per_group:,}</div><div class="label">每组最小样本量</div></div>', unsafe_allow_html=True)
    with c2:
        st.markdown(f'<div class="metric-box"><div class="value">{total_needed:,}</div><div class="label">总样本量</div></div>', unsafe_allow_html=True)
    with c3:
        st.markdown(f'<div class="metric-box"><div class="value">{abs(effect):.3f}</div><div class="label">效应量 ({effect_label})</div></div>', unsafe_allow_html=True)

    # ── 流量 / 时间换算 ──
    st.subheader("📅 流量 & 时间换算")
    c4, c5 = st.columns(2)
    with c4:
        daily_traffic = st.number_input("实验日流量（进入分流的总用户数/天）", min_value=100, value=10000, step=100, help="每天有多少用户进入实验分流")
        split_ratio = st.number_input("实验组分流比例 (%)", min_value=1, max_value=99, value=50, step=1, help="MA中设置的实验组比例")
        exp_daily = int(daily_traffic * split_ratio / 100)
        ctrl_daily = daily_traffic - exp_daily
        min_daily = min(exp_daily, ctrl_daily)
        if min_daily > 0:
            required_days = int(np.ceil(n_per_group / min_daily))
        else:
            required_days = "—"
        st.markdown(f'<div class="metric-box"><div class="value">{required_days}</div><div class="label">最少实验天数（瓶颈组日流量 {min_daily:,}）</div></div>', unsafe_allow_html=True)

    with c5:
        available_days = st.number_input("可用实验天数", min_value=1, max_value=365, value=14, step=1)
        needed_daily = int(np.ceil(n_per_group / available_days))
        st.markdown(f'<div class="metric-box"><div class="value">{needed_daily:,}</div><div class="label">每组每日最少流量（{available_days}天）</div></div>', unsafe_allow_html=True)

    # ── 一句话建议 ──
    if isinstance(required_days, int) and available_days >= required_days:
        st.success(f"✅ 当前日流量 {daily_traffic:,} 足够，{required_days} 天即可完成实验")
    elif isinstance(required_days, int):
        st.warning(f"⚠️ 日流量不足，需 {required_days} 天，当前只计划 {available_days} 天。建议：降低 α/提高 MDE，或增加日流量")
    else:
        st.info("请填入日流量以计算实验天数")


# ═══════════════════════════════════════════════════════════
# TAB 2: 事后评估
# ═══════════════════════════════════════════════════════════
with tab2:
    eval_type = st.radio("指标类型", ["概率类（CTR / 转化率）", "均值类（人均指标）"], horizontal=True, key="eval_type")
    eval_is_prop = "概率" in eval_type

    data_mode = st.radio("数据输入方式", ["汇总数据", "上传CSV / 粘贴明细"], horizontal=True)

    if data_mode == "汇总数据":
        c1, c2 = st.columns(2)
        if eval_is_prop:
            with c1:
                st.markdown("**对照组**")
                ctrl_users = st.number_input("对照组样本量（曝光UV）", min_value=1, value=10000, step=100, key="ctrl_n")
                ctrl_events = st.number_input("对照组事件数（点击/转化UV）", min_value=0, value=500, step=10, key="ctrl_e")
            with c2:
                st.markdown("**实验组**")
                exp_users = st.number_input("实验组样本量（曝光UV）", min_value=1, value=10000, step=100, key="exp_n")
                exp_events = st.number_input("实验组事件数（点击/转化UV）", min_value=0, value=550, step=10, key="exp_e")

            if st.button("计算", type="primary", key="prop_calc"):
                ctrl_rate = ctrl_events / ctrl_users
                exp_rate = exp_events / exp_users
                count = np.array([exp_events, ctrl_events])
                nobs = np.array([exp_users, ctrl_users])
                z_stat, p_val = proportions_ztest(count, nobs, alternative='two-sided')
                diff = exp_rate - ctrl_rate
                se_diff = np.sqrt(exp_rate*(1-exp_rate)/exp_users + ctrl_rate*(1-ctrl_rate)/ctrl_users)
                ci_diff_low = diff - 1.96 * se_diff
                ci_diff_high = diff + 1.96 * se_diff
                relative_lift = (exp_rate / ctrl_rate - 1) * 100

                st.divider()
                color = "green" if p_val < 0.05 else "red"
                st.markdown(f'<div class="result-card {color}">', unsafe_allow_html=True)
                res_c1, res_c2, res_c3, res_c4 = st.columns(4)
                with res_c1:
                    st.metric("对照组率", f"{ctrl_rate:.3%}")
                with res_c2:
                    st.metric("实验组率", f"{exp_rate:.3%}", delta=f"{diff:.2%}")
                with res_c3:
                    st.metric("相对提升", f"{relative_lift:+.2f}%")
                with res_c4:
                    sig_text = f'<span class="{"sig-yes" if p_val < 0.05 else "sig-no"}">{p_val:.4f}</span>'
                    st.markdown(f"**P值**  {sig_text}", unsafe_allow_html=True)
                    st.caption(f'{"✅ 显著" if p_val < 0.05 else "❌ 不显著"}')
                st.markdown(f"**95% 置信区间**: 差值 [{ci_diff_low:.4%}, {ci_diff_high:.4%}]（绝对增量）")
                st.markdown('</div>', unsafe_allow_html=True)

        else:  # 均值类，汇总数据
            with c1:
                st.markdown("**对照组**")
                ctrl_n = st.number_input("对照组样本量", min_value=2, value=1000, step=100, key="ctrl_n_mean")
                ctrl_mean = st.number_input("对照组均值", value=10.0, step=0.5, key="ctrl_mean")
                ctrl_sd = st.number_input("对照组标准差", min_value=0.01, value=5.0, step=0.5, key="ctrl_sd")
            with c2:
                st.markdown("**实验组**")
                exp_n = st.number_input("实验组样本量", min_value=2, value=1000, step=100, key="exp_n_mean")
                exp_mean = st.number_input("实验组均值", value=10.5, step=0.5, key="exp_mean")
                exp_sd = st.number_input("实验组标准差", min_value=0.01, value=5.0, step=0.5, key="exp_sd")

            if st.button("计算", type="primary", key="mean_calc"):
                # Welch's t-test using summary stats
                se = np.sqrt(exp_sd**2 / exp_n + ctrl_sd**2 / ctrl_n)
                t_stat = (exp_mean - ctrl_mean) / se
                df_num = (exp_sd**2 / exp_n + ctrl_sd**2 / ctrl_n) ** 2
                df_den = ((exp_sd**2 / exp_n)**2 / (exp_n - 1) + (ctrl_sd**2 / ctrl_n)**2 / (ctrl_n - 1))
                df_welch = df_num / df_den
                p_val = 2 * stats.t.sf(abs(t_stat), df_welch)
                diff = exp_mean - ctrl_mean

                st.divider()
                color = "green" if p_val < 0.05 else "red"
                st.markdown(f'<div class="result-card {color}">', unsafe_allow_html=True)
                res_c1, res_c2, res_c3, res_c4 = st.columns(4)
                with res_c1:
                    st.metric("对照组均值", f"{ctrl_mean:.4f}")
                with res_c2:
                    st.metric("实验组均值", f"{exp_mean:.4f}", delta=f"{diff:+.4f}")
                with res_c3:
                    st.metric("相对变化", f"{diff/ctrl_mean*100:+.2f}%")
                with res_c4:
                    sig_text = f'<span class="{"sig-yes" if p_val < 0.05 else "sig-no"}">{p_val:.4f}</span>'
                    st.markdown(f"**P值**  {sig_text}", unsafe_allow_html=True)
                    st.caption(f'{"✅ 显著" if p_val < 0.05 else "❌ 不显著"}')
                st.markdown(f"**Welch\'s t-test** | t = {t_stat:.4f} | df = {df_welch:.1f}")
                st.markdown('</div>', unsafe_allow_html=True)

    else:  # CSV / 明细上传
        st.info("上传 CSV 文件，需包含以下列：")
        if eval_is_prop:
            st.code("group, users, events\n# group: control/experiment, users: 曝光UV, events: 点击UV")
        else:
            st.code("group, value\n# group: control/experiment, value: 每人指标值（如订单数）")

        uploaded = st.file_uploader("选择CSV文件", type=["csv"])
        if uploaded:
            df = pd.read_csv(uploaded)
            st.dataframe(df.head(10), use_container_width=True)

            if st.button("计算", type="primary", key="csv_calc"):
                if eval_is_prop:
                    ctrl = df[df['group'] == 'control']
                    exp = df[df['group'] == 'experiment']
                    ctrl_users, ctrl_events = ctrl['users'].sum(), ctrl['events'].sum()
                    exp_users, exp_events = exp['users'].sum(), exp['events'].sum()

                    count = np.array([exp_events, ctrl_events])
                    nobs = np.array([exp_users, ctrl_users])
                    z_stat, p_val = proportions_ztest(count, nobs, alternative='two-sided')

                    ctrl_rate = ctrl_events / ctrl_users
                    exp_rate = exp_events / exp_users
                    diff = exp_rate - ctrl_rate
                    se_diff = np.sqrt(exp_rate*(1-exp_rate)/exp_users + ctrl_rate*(1-ctrl_rate)/ctrl_users)
                    ci_diff_low = diff - 1.96 * se_diff
                    ci_diff_high = diff + 1.96 * se_diff

                    st.success(f"对照组率: {ctrl_rate:.3%} | 实验组率: {exp_rate:.3%} | 差值: {diff:.3%} | P值: {p_val:.4f}")
                    st.caption(f"95% CI 差值: [{ci_diff_low:.4%}, {ci_diff_high:.4%}]")
                else:
                    ctrl_vals = df[df['group'] == 'control']['value']
                    exp_vals = df[df['group'] == 'experiment']['value']
                    t_stat, p_val = stats.ttest_ind(exp_vals, ctrl_vals, equal_var=False)

                    diff = exp_vals.mean() - ctrl_vals.mean()
                    st.success(f"对照组均值: {ctrl_vals.mean():.4f} | 实验组均值: {exp_vals.mean():.4f} | 差值: {diff:+.4f} | P值: {p_val:.4f}")
                    st.caption(f"Welch's t-test | n(ctrl)={len(ctrl_vals)}, n(exp)={len(exp_vals)}")


# ═══════════════════════════════════════════════════════════
# TAB 3: 指标口径
# ═══════════════════════════════════════════════════════════
with tab3:
    st.markdown("""
    ### 小蚕常用指标 & 对应工具设置

    | 指标 | 类型 | 基线值参考 | 典型MDE |
    |------|------|-----------|---------|
    | 时段专区活动CTR（次数） | 概率类 | ~4% | 相对+10% |
    | 时段专区活动CTR（用户） | 概率类 | ~67% | 相对+5% |
    | DAU→活动曝光转化 | 概率类 | ~2% | 相对+10% |
    | DAU→活动点击转化 | 概率类 | ~1% | 相对+10% |
    | 人均领券数 | 均值类 | 需查数据库 | — |
    | 人均下单金额 | 均值类 | 需查数据库 | — |

    ### 参数建议

    | 场景 | α | 1-β |
    |------|---|-----|
    | 常规AB实验 | 0.05 | 0.80 |
    | 高风险实验（涉及收入/成本） | 0.01 | 0.90 |
    | 快速探索 | 0.10 | 0.80 |

    ### 事后评估数据准备

    **概率类**：从 StarRocks 拉取实验组/对照组的曝光UV和点击UV（按日拆分或汇总均可）

    **均值类**：拉取每个用户的指标值明细，或提供汇总的 n、mean、sd

    ### 注意事项

    - 使用 **Welch's t-test**（不假设方差相等），比 Student's t-test 更稳健
    - 事后评估前先检查 **SRM（样本比例失衡）**：实验组和对照组的实际用户量比例是否匹配预设分流比
    - **不要 peeking**：实验期间不要每天跑显著性检验，等实验跑完再评估
    """)
