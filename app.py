import json
import numpy as np
import streamlit as st
import streamlit.components.v1

st.set_page_config(page_title="交互式模拟调制系统仿真", layout="wide")

st.markdown(
    """
    <style>
    .stApp {
        background: linear-gradient(180deg, #eef2f7 0%, #f7f8fc 100%) !important;
    }
    footer {
        visibility: hidden;
    }
    h1 {
        text-align: center;
        font-size: 3rem;
        font-weight: 700;
    }
    div[data-testid="stVerticalBlockBorderWrapper"] {
        background-color: #ffffff;
        border-radius: 16px;
        box-shadow: 0 4px 12px rgba(0, 0, 0, 0.08);
        padding: 1.6rem 1.8rem;
        border: none;
    }
    div[data-testid="stVerticalBlockBorderWrapper"]:has(.st-key-am_reset) {
        border-top: 4px solid #e74c3c;
    }
    div[data-testid="stVerticalBlockBorderWrapper"]:has(.st-key-fm_reset) {
        border-top: 4px solid #3498db;
    }
    div[data-testid="stVerticalBlockBorderWrapper"]:has(.st-key-pm_reset) {
        border-top: 4px solid #2ecc71;
    }
    .metric-panel {
        background: #ffffff;
        border: 1px solid #e5e7eb;
        border-radius: 10px;
        padding: 10px 12px;
        margin-top: 10px;
    }
    .metric-title {
        font-size: 0.9rem;
        font-weight: 700;
        color: #333333;
        margin-bottom: 6px;
    }
    .metric-row {
        display: flex;
        justify-content: space-between;
        align-items: center;
        font-size: 0.85rem;
        color: #555555;
        line-height: 1.7;
    }
    .metric-value {
        font-weight: 700;
        color: #333333;
    }
    .metric-ok {
        font-weight: 700;
        color: #2ecc71;
    }
    .metric-warn {
        font-weight: 700;
        color: #e74c3c;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

st.title("交互式模拟调制系统仿真")
st.markdown(
    "<p style='text-align: center; color: #8a94a6; font-size: 0.95rem; margin-top: -0.6rem;'>AM・FM・PM 调制原理交互演示</p>",
    unsafe_allow_html=True,
)


def am_signal(Am, fm, mu, Ac, fc, t):
    message = Am * np.cos(2 * np.pi * fm * t)
    carrier = Ac * np.cos(2 * np.pi * fc * t)
    am = Ac * (1 + mu * np.cos(2 * np.pi * fm * t)) * np.cos(2 * np.pi * fc * t)
    return message, carrier, am


def fm_signal(Am, fm, df, Ac, fc, t):
    message = Am * np.cos(2 * np.pi * fm * t)
    carrier = Ac * np.cos(2 * np.pi * fc * t)
    fm_sig = Ac * np.cos(2 * np.pi * fc * t + (df / fm) * np.sin(2 * np.pi * fm * t))
    return message, carrier, fm_sig


def pm_signal(Am, fm, kp, Ac, fc, t):
    message = Am * np.cos(2 * np.pi * fm * t)
    carrier = Ac * np.cos(2 * np.pi * fc * t)
    pm_sig = Ac * np.cos(2 * np.pi * fc * t + kp * np.cos(2 * np.pi * fm * t))
    return message, carrier, pm_sig


def build_wave_html(mode, Am, fm, third, Ac, fc):
    html_template = """<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="UTF-8">
<style>
  html, body {
    margin: 0;
    padding: 0;
    background: #ffffff;
    font-family: "Microsoft YaHei", "SimHei", sans-serif;
  }
  .wrap {
    padding: 10px 12px 6px 12px;
    box-sizing: border-box;
  }
  .controls {
    display: flex;
    gap: 10px;
    margin-bottom: 8px;
  }
  .btn {
    border: none;
    cursor: pointer;
    font-size: 14px;
    padding: 8px 18px;
    border-radius: 8px;
    font-family: inherit;
  }
  .btn-play {
    background: linear-gradient(90deg, #667eea, #764ba2);
    color: #ffffff;
  }
  .btn-reset {
    background: #ffffff;
    color: #555555;
    border: 1px solid #cccccc;
  }
  .canvas-box {
    margin-bottom: 8px;
  }
  canvas {
    display: block;
    width: 100%;
    height: 160px;
    background: #ffffff;
    border-radius: 8px;
  }
</style>
</head>
<body>
<div class="wrap">
  <div class="controls">
    <button id="playBtn" class="btn btn-play">▶ 播放</button>
    <button id="resetBtn" class="btn btn-reset">⟲ 重置</button>
  </div>
  <div class="canvas-box"><canvas id="canvasMsg"></canvas></div>
  <div class="canvas-box"><canvas id="canvasCar"></canvas></div>
  <div class="canvas-box"><canvas id="canvasMod"></canvas></div>
</div>
<script>
const params = **PARAMS**;

const SPEED = 0.2;
const SAMPLES = 1500;
const COLORS = {
  msg: '#e74c3c',
  car: '#2ecc71',
  mod: '#3498db'
};

let playing = false;
let phase = 0;
let lastTime = performance.now();

const playBtn = document.getElementById('playBtn');
const resetBtn = document.getElementById('resetBtn');
const canvasMsg = document.getElementById('canvasMsg');
const canvasCar = document.getElementById('canvasCar');
const canvasMod = document.getElementById('canvasMod');

const plots = [
  {
    canvas: canvasMsg,
    title: '消息信号 m (t)',
    color: COLORS.msg,
    showTimeLabel: false,
    compute: function (t) {
      return params.Am * Math.cos(2 * Math.PI * params.fm * (t + phase));
    },
    yMax: function () { return 5.5; }
  },
  {
    canvas: canvasCar,
    title: '载波 c (t)',
    color: COLORS.car,
    showTimeLabel: false,
    compute: function (t) {
      return params.Ac * Math.cos(2 * Math.PI * params.fc * (t + phase));
    },
    yMax: function () { return 5.5; }
  },
  {
    canvas: canvasMod,
    title: params.mode + ' 已调信号 s (t)',
    color: COLORS.mod,
    showTimeLabel: true,
    compute: function (t) {
      const tp = t + phase;
      if (params.mode === 'FM') {
        return params.Ac * Math.cos(2 * Math.PI * params.fc * tp + (params.df / params.fm) * Math.sin(2 * Math.PI * params.fm * tp));
      }
      if (params.mode === 'PM') {
        return params.Ac * Math.cos(2 * Math.PI * params.fc * tp + params.kp * Math.cos(2 * Math.PI * params.fm * tp));
      }
      return params.Ac * (1 + params.mu * Math.cos(2 * Math.PI * params.fm * tp)) * Math.cos(2 * Math.PI * params.fc * tp);
    },
    yMax: function () {
      if (params.mode === 'FM' || params.mode === 'PM') {
        return params.Ac * 1.15;
      }
      return params.Ac * (1 + params.mu) * 1.15;
    }
  }
];

function fitCanvas(canvas) {
  const dpr = window.devicePixelRatio || 1;
  const w = canvas.clientWidth;
  const h = canvas.clientHeight;
  if (canvas.width !== Math.round(w * dpr) || canvas.height !== Math.round(h * dpr)) {
    canvas.width = Math.round(w * dpr);
    canvas.height = Math.round(h * dpr);
  }
  const ctx = canvas.getContext('2d');
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  return { ctx: ctx, w: w, h: h };
}

function drawPlot(plot) {
  const fitted = fitCanvas(plot.canvas);
  const ctx = fitted.ctx;
  const w = fitted.w;
  const h = fitted.h;
  const padLeft = 58;
  const padRight = 14;
  const padTop = 26;
  const padBottom = 36;
  const plotW = w - padLeft - padRight;
  const plotH = h - padTop - padBottom;
  let yMax = plot.yMax();
  if (yMax <= 0) { yMax = 1e-9; }

  ctx.clearRect(0, 0, w, h);
  ctx.fillStyle = '#ffffff';
  ctx.fillRect(0, 0, w, h);

  ctx.fillStyle = plot.color;
  ctx.font = 'bold 13px "Microsoft YaHei", "SimHei", sans-serif';
  ctx.textAlign = 'left';
  ctx.textBaseline = 'alphabetic';
  ctx.fillText(plot.title, 8, 18);

  const xTicks = [0, 0.2, 0.4, 0.6, 0.8, 1.0];
  const yTicks = [-1, -0.5, 0, 0.5, 1];

  ctx.strokeStyle = 'rgba(128, 128, 128, 0.25)';
  ctx.lineWidth = 1;
  for (let i = 0; i < xTicks.length; i++) {
    const x = padLeft + plotW * xTicks[i];
    ctx.beginPath();
    ctx.moveTo(x, padTop);
    ctx.lineTo(x, padTop + plotH);
    ctx.stroke();
  }
  for (let i = 0; i < yTicks.length; i++) {
    const y = padTop + plotH * (1 - (yTicks[i] + 1) / 2);
    ctx.beginPath();
    ctx.moveTo(padLeft, y);
    ctx.lineTo(padLeft + plotW, y);
    ctx.stroke();
  }

  ctx.strokeStyle = '#999999';
  ctx.beginPath();
  ctx.moveTo(padLeft, padTop);
  ctx.lineTo(padLeft, padTop + plotH);
  ctx.lineTo(padLeft + plotW, padTop + plotH);
  ctx.stroke();

  ctx.beginPath();
  for (let i = 0; i < xTicks.length; i++) {
    const x = padLeft + plotW * xTicks[i];
    ctx.moveTo(x, padTop + plotH);
    ctx.lineTo(x, padTop + plotH + 4);
  }
  for (let i = 0; i < yTicks.length; i++) {
    const y = padTop + plotH * (1 - (yTicks[i] + 1) / 2);
    ctx.moveTo(padLeft - 4, y);
    ctx.lineTo(padLeft, y);
  }
  ctx.stroke();

  ctx.fillStyle = '#777777';
  ctx.font = '10px "Microsoft YaHei", "SimHei", sans-serif';
  ctx.textAlign = 'center';
  ctx.textBaseline = 'top';
  for (let i = 0; i < xTicks.length; i++) {
    const x = padLeft + plotW * xTicks[i];
    ctx.fillText(xTicks[i].toFixed(1), x, padTop + plotH + 6);
  }
  ctx.textAlign = 'right';
  ctx.textBaseline = 'middle';
  for (let i = 0; i < yTicks.length; i++) {
    const y = padTop + plotH * (1 - (yTicks[i] + 1) / 2);
    ctx.fillText((yTicks[i] * yMax).toFixed(2), padLeft - 7, y);
  }
  if (plot.showTimeLabel) {
    ctx.textAlign = 'center';
    ctx.textBaseline = 'alphabetic';
    ctx.fillText('时间 (s)', padLeft + plotW / 2, h - 6);
  }

  ctx.strokeStyle = plot.color;
  ctx.lineWidth = 1.4;
  ctx.lineJoin = 'round';
  ctx.beginPath();
  for (let i = 0; i < SAMPLES; i++) {
    const t = i / (SAMPLES - 1);
    const value = plot.compute(t);
    const x = padLeft + plotW * t;
    const y = padTop + plotH * (1 - (value / yMax + 1) / 2);
    if (i === 0) {
      ctx.moveTo(x, y);
    } else {
      ctx.lineTo(x, y);
    }
  }
  ctx.stroke();
}

function drawAll() {
  for (let i = 0; i < plots.length; i++) {
    drawPlot(plots[i]);
  }
}

function animate() {
  const now = performance.now();
  let dt = (now - lastTime) / 1000;
  if (dt < 0) { dt = 0; }
  if (dt > 0.1) { dt = 0.1; }
  lastTime = now;
  if (playing) {
    phase += SPEED * dt;
  }
  drawAll();
  requestAnimationFrame(animate);
}

playBtn.addEventListener('click', function () {
  playing = !playing;
  playBtn.textContent = playing ? '⏸ 暂停' : '▶ 播放';
});

resetBtn.addEventListener('click', function () {
  phase = 0;
  playing = false;
  playBtn.textContent = '▶ 播放';
  lastTime = performance.now();
  drawAll();
});

drawAll();
requestAnimationFrame(animate);
</script>
</body>
</html>"""
    if mode == "AM":
        params = {"mode": mode, "Am": Am, "fm": fm, "mu": third, "Ac": Ac, "fc": fc}
    elif mode == "FM":
        params = {"mode": mode, "Am": Am, "fm": fm, "df": third, "Ac": Ac, "fc": fc}
    else:
        params = {"mode": mode, "Am": Am, "fm": fm, "kp": third, "Ac": Ac, "fc": fc}
    return html_template.replace("**PARAMS**", json.dumps(params))


t = np.linspace(0, 1, 2000)

if "am_playing" not in st.session_state:
    st.session_state.am_playing = False
if "am_phase" not in st.session_state:
    st.session_state.am_phase = 0.0
if "fm_playing" not in st.session_state:
    st.session_state.fm_playing = False
if "fm_phase" not in st.session_state:
    st.session_state.fm_phase = 0.0
if "pm_playing" not in st.session_state:
    st.session_state.pm_playing = False
if "pm_phase" not in st.session_state:
    st.session_state.pm_phase = 0.0


with st.container(border=True):
    st.subheader("📻 幅度调制 (AM)")
    st.caption("利用基带信号线性控制高频载波的幅度，使已调信号的包络随消息信号变化。")
    with st.expander("查看调制公式", expanded=False):
        st.latex(r"s(t)=A_c\left[1+\mu\cos(2\pi f_m t)\right]\cos(2\pi f_c t)")
    am_left, am_right = st.columns([1, 3])
    with am_left:
        if st.button("⟲ 重置参数", key="am_reset", use_container_width=True):
            st.session_state.am_Am = 1.0
            st.session_state.am_fm = 5
            st.session_state.am_mu = 0.8
            st.session_state.am_Ac = 1.0
            st.session_state.am_fc = 50
            st.rerun()
        am_Am_val = st.empty()
        Am = st.slider("消息幅度", 0.0, 5.0, 1.0, 0.1, key="am_Am", label_visibility="collapsed")
        am_Am_val.markdown(
            f'<div style="display:flex;justify-content:space-between;align-items:center;">'
            f'<span style="color:#444444;">消息幅度</span>'
            f'<span style="color:#667eea;font-weight:700;">{Am}</span>'
            f'</div>',
            unsafe_allow_html=True,
        )
        am_fm_val = st.empty()
        fm = st.slider("消息频率 (Hz)", 1, 20, 5, key="am_fm", label_visibility="collapsed")
        am_fm_val.markdown(
            f'<div style="display:flex;justify-content:space-between;align-items:center;">'
            f'<span style="color:#444444;">消息频率 (Hz)</span>'
            f'<span style="color:#667eea;font-weight:700;">{fm}</span>'
            f'</div>',
            unsafe_allow_html=True,
        )
        am_mu_val = st.empty()
        mu = st.slider("调制指数", 0.0, 2.0, 0.8, 0.05, key="am_mu", label_visibility="collapsed")
        am_mu_val.markdown(
            f'<div style="display:flex;justify-content:space-between;align-items:center;">'
            f'<span style="color:#444444;">调制指数</span>'
            f'<span style="color:#667eea;font-weight:700;">{mu}</span>'
            f'</div>',
            unsafe_allow_html=True,
        )
        am_Ac_val = st.empty()
        Ac = st.slider("载波幅度", 0.0, 5.0, 1.0, 0.1, key="am_Ac", label_visibility="collapsed")
        am_Ac_val.markdown(
            f'<div style="display:flex;justify-content:space-between;align-items:center;">'
            f'<span style="color:#444444;">载波幅度</span>'
            f'<span style="color:#667eea;font-weight:700;">{Ac}</span>'
            f'</div>',
            unsafe_allow_html=True,
        )
        am_fc_val = st.empty()
        fc = st.slider("载波频率 (Hz)", 20, 200, 50, key="am_fc", label_visibility="collapsed")
        am_fc_val.markdown(
            f'<div style="display:flex;justify-content:space-between;align-items:center;">'
            f'<span style="color:#444444;">载波频率 (Hz)</span>'
            f'<span style="color:#667eea;font-weight:700;">{fc}</span>'
            f'</div>',
            unsafe_allow_html=True,
        )
        if mu > 1:
            st.warning("过调制：包络失真")
        am_eta = mu ** 2 / (2 + mu ** 2) * 100
        am_status = "过调制" if mu > 1 else "正常"
        am_status_class = "metric-warn" if mu > 1 else "metric-ok"
        st.markdown(
            f'<div class="metric-panel">'
            f'<div class="metric-title">实时指标</div>'
            f'<div class="metric-row"><span>带宽 B</span><span class="metric-value">{2 * fm} Hz</span></div>'
            f'<div class="metric-row"><span>功率利用率 η</span><span class="metric-value">{am_eta:.1f}%</span></div>'
            f'<div class="metric-row"><span>状态</span><span class="{am_status_class}">{am_status}</span></div>'
            f'</div>',
            unsafe_allow_html=True,
        )
    with am_right:
        am_html = build_wave_html("AM", Am, fm, mu, Ac, fc)
        st.components.v1.html(am_html, height=600)
        st.markdown(
            "<span style='color:red'>■ 消息信号</span>&nbsp;&nbsp;&nbsp;"
            "<span style='color:green'>■ 载波</span>&nbsp;&nbsp;&nbsp;"
            "<span style='color:blue'>■ 已调信号</span>",
            unsafe_allow_html=True,
        )
        code_str = f"""# 幅度调制 (AM) 独立可运行脚本
import numpy as np
import matplotlib.pyplot as plt

# 中文显示设置
plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False

# 参数（当前滑块值）
Am = {Am}
fm = {fm}
mu = {mu}
Ac = {Ac}
fc = {fc}

# 时间轴
t = np.linspace(0, 1, 3000)

# 消息信号、载波、AM 已调信号
message = Am * np.cos(2 * np.pi * fm * t)
carrier = Ac * np.cos(2 * np.pi * fc * t)
am_sig = Ac * (1 + mu * np.cos(2 * np.pi * fm * t)) * np.cos(2 * np.pi * fc * t)

# 绘图
fig, ax = plt.subplots(figsize=(10, 3.8), dpi=100)
fig.patch.set_facecolor('white')
ax.set_facecolor('white')
ax.plot(t, message, color='red', label='消息信号', linewidth=1.2)
ax.plot(t, carrier, color='green', label='载波', linewidth=1.2)
ax.plot(t, am_sig, color='blue', label='已调信号', linewidth=1.2)
ax.set_xlabel('时间 (s)')
ax.set_ylabel('幅度')
ax.set_xlim(0, 1)
ax.set_ylim(-6, 6)
ax.grid(True, color='lightgray', alpha=0.25)
ax.tick_params(labelsize=9)
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)
ax.legend(frameon=False, loc='upper right')
plt.show()
"""
        with st.expander("📄 查看生成此波形的 Python 代码", expanded=False):
            st.code(code_str, language="python")
    st.caption("提示：把调制指数调到 1 以上，观察过调制导致的包络失真")

with st.container(border=True):
    st.subheader("🌊 频率调制 (FM)")
    st.caption("利用基带信号控制载波的瞬时频率，使载波频率随消息信号线性偏移。")
    with st.expander("查看调制公式", expanded=False):
        st.latex(r"s(t)=A_c\cos\left(2\pi f_c t+\frac{\Delta f}{f_m}\sin(2\pi f_m t)\right)")
    fm_left, fm_right = st.columns([1, 3])
    with fm_left:
        if st.button("⟲ 重置参数", key="fm_reset", use_container_width=True):
            st.session_state.fm_Am = 1.0
            st.session_state.fm_fm = 5
            st.session_state.fm_df = 10
            st.session_state.fm_Ac = 1.0
            st.session_state.fm_fc = 50
            st.rerun()
        fm_Am_val = st.empty()
        fm_Am = st.slider("消息幅度", 0.0, 5.0, 1.0, 0.1, key="fm_Am", label_visibility="collapsed")
        fm_Am_val.markdown(
            f'<div style="display:flex;justify-content:space-between;align-items:center;">'
            f'<span style="color:#444444;">消息幅度</span>'
            f'<span style="color:#667eea;font-weight:700;">{fm_Am}</span>'
            f'</div>',
            unsafe_allow_html=True,
        )
        fm_fm_val = st.empty()
        fm_fm = st.slider("消息频率 (Hz)", 1, 20, 5, key="fm_fm", label_visibility="collapsed")
        fm_fm_val.markdown(
            f'<div style="display:flex;justify-content:space-between;align-items:center;">'
            f'<span style="color:#444444;">消息频率 (Hz)</span>'
            f'<span style="color:#667eea;font-weight:700;">{fm_fm}</span>'
            f'</div>',
            unsafe_allow_html=True,
        )
        fm_df_val = st.empty()
        fm_df = st.slider("频偏 (Hz)", 0, 50, 10, key="fm_df", label_visibility="collapsed")
        fm_df_val.markdown(
            f'<div style="display:flex;justify-content:space-between;align-items:center;">'
            f'<span style="color:#444444;">频偏 (Hz)</span>'
            f'<span style="color:#667eea;font-weight:700;">{fm_df}</span>'
            f'</div>',
            unsafe_allow_html=True,
        )
        fm_Ac_val = st.empty()
        fm_Ac = st.slider("载波幅度", 0.0, 5.0, 1.0, 0.1, key="fm_Ac", label_visibility="collapsed")
        fm_Ac_val.markdown(
            f'<div style="display:flex;justify-content:space-between;align-items:center;">'
            f'<span style="color:#444444;">载波幅度</span>'
            f'<span style="color:#667eea;font-weight:700;">{fm_Ac}</span>'
            f'</div>',
            unsafe_allow_html=True,
        )
        fm_fc_val = st.empty()
        fm_fc = st.slider("载波频率 (Hz)", 20, 200, 50, key="fm_fc", label_visibility="collapsed")
        fm_fc_val.markdown(
            f'<div style="display:flex;justify-content:space-between;align-items:center;">'
            f'<span style="color:#444444;">载波频率 (Hz)</span>'
            f'<span style="color:#667eea;font-weight:700;">{fm_fc}</span>'
            f'</div>',
            unsafe_allow_html=True,
        )
        fm_beta = fm_df / fm_fm
        st.markdown(
            f'<div class="metric-panel">'
            f'<div class="metric-title">实时指标</div>'
            f'<div class="metric-row"><span>调制指数 β</span><span class="metric-value">{fm_beta:.2f}</span></div>'
            f'<div class="metric-row"><span>卡森带宽 B</span><span class="metric-value">{2 * (fm_df + fm_fm)} Hz</span></div>'
            f'<div class="metric-row"><span>状态</span><span class="metric-ok">正常</span></div>'
            f'</div>',
            unsafe_allow_html=True,
        )
    with fm_right:
        fm_html = build_wave_html("FM", fm_Am, fm_fm, fm_df, fm_Ac, fm_fc)
        st.components.v1.html(fm_html, height=600)
        st.markdown(
            "<span style='color:red'>■ 消息信号</span>&nbsp;&nbsp;&nbsp;"
            "<span style='color:green'>■ 载波</span>&nbsp;&nbsp;&nbsp;"
            "<span style='color:blue'>■ 已调信号</span>",
            unsafe_allow_html=True,
        )
        code_str = f"""# 频率调制 (FM) 独立可运行脚本
import numpy as np
import matplotlib.pyplot as plt

# 中文显示设置
plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False

# 参数（当前滑块值）
Am = {fm_Am}
fm = {fm_fm}
df = {fm_df}
Ac = {fm_Ac}
fc = {fm_fc}

# 时间轴
t = np.linspace(0, 1, 3000)

# 消息信号、载波、FM 已调信号
message = Am * np.cos(2 * np.pi * fm * t)
carrier = Ac * np.cos(2 * np.pi * fc * t)
fm_sig = Ac * np.cos(2 * np.pi * fc * t + (df / fm) * np.sin(2 * np.pi * fm * t))

# 绘图
fig, ax = plt.subplots(figsize=(10, 3.8), dpi=100)
fig.patch.set_facecolor('white')
ax.set_facecolor('white')
ax.plot(t, message, color='red', label='消息信号', linewidth=1.2)
ax.plot(t, carrier, color='green', label='载波', linewidth=1.2)
ax.plot(t, fm_sig, color='blue', label='已调信号', linewidth=1.2)
ax.set_xlabel('时间 (s)')
ax.set_ylabel('幅度')
ax.set_xlim(0, 1)
ax.set_ylim(-6, 6)
ax.grid(True, color='lightgray', alpha=0.25)
ax.tick_params(labelsize=9)
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)
ax.legend(frameon=False, loc='upper right')
plt.show()
"""
        with st.expander("📄 查看生成此波形的 Python 代码", expanded=False):
            st.code(code_str, language="python")
    st.caption("提示：增大频偏观察瞬时频率的疏密变化，β 越大带宽越宽")

with st.container(border=True):
    st.subheader("🌀 相位调制 (PM)")
    st.caption("利用基带信号控制载波的瞬时相位，使载波相位随消息信号线性偏移。")
    with st.expander("查看调制公式", expanded=False):
        st.latex(r"s(t)=A_c\cos\left(2\pi f_c t+k_p\cos(2\pi f_m t)\right)")
    pm_left, pm_right = st.columns([1, 3])
    with pm_left:
        if st.button("⟲ 重置参数", key="pm_reset", use_container_width=True):
            st.session_state.pm_Am = 1.0
            st.session_state.pm_fm = 5
            st.session_state.pm_kp = 1.57
            st.session_state.pm_Ac = 1.0
            st.session_state.pm_fc = 50
            st.rerun()
        pm_Am_val = st.empty()
        pm_Am = st.slider("消息幅度", 0.0, 5.0, 1.0, 0.1, key="pm_Am", label_visibility="collapsed")
        pm_Am_val.markdown(
            f'<div style="display:flex;justify-content:space-between;align-items:center;">'
            f'<span style="color:#444444;">消息幅度</span>'
            f'<span style="color:#667eea;font-weight:700;">{pm_Am}</span>'
            f'</div>',
            unsafe_allow_html=True,
        )
        pm_fm_val = st.empty()
        pm_fm = st.slider("消息频率 (Hz)", 1, 20, 5, key="pm_fm", label_visibility="collapsed")
        pm_fm_val.markdown(
            f'<div style="display:flex;justify-content:space-between;align-items:center;">'
            f'<span style="color:#444444;">消息频率 (Hz)</span>'
            f'<span style="color:#667eea;font-weight:700;">{pm_fm}</span>'
            f'</div>',
            unsafe_allow_html=True,
        )
        pm_kp_val = st.empty()
        pm_kp = st.slider("相位偏移 (rad)", 0.0, 6.28, 1.57, 0.01, key="pm_kp", label_visibility="collapsed")
        pm_kp_val.markdown(
            f'<div style="display:flex;justify-content:space-between;align-items:center;">'
            f'<span style="color:#444444;">相位偏移 (rad)</span>'
            f'<span style="color:#667eea;font-weight:700;">{pm_kp}</span>'
            f'</div>',
            unsafe_allow_html=True,
        )
        pm_Ac_val = st.empty()
        pm_Ac = st.slider("载波幅度", 0.0, 5.0, 1.0, 0.1, key="pm_Ac", label_visibility="collapsed")
        pm_Ac_val.markdown(
            f'<div style="display:flex;justify-content:space-between;align-items:center;">'
            f'<span style="color:#444444;">载波幅度</span>'
            f'<span style="color:#667eea;font-weight:700;">{pm_Ac}</span>'
            f'</div>',
            unsafe_allow_html=True,
        )
        pm_fc_val = st.empty()
        pm_fc = st.slider("载波频率 (Hz)", 20, 200, 50, key="pm_fc", label_visibility="collapsed")
        pm_fc_val.markdown(
            f'<div style="display:flex;justify-content:space-between;align-items:center;">'
            f'<span style="color:#444444;">载波频率 (Hz)</span>'
            f'<span style="color:#667eea;font-weight:700;">{pm_fc}</span>'
            f'</div>',
            unsafe_allow_html=True,
        )
        st.markdown(
            f'<div class="metric-panel">'
            f'<div class="metric-title">实时指标</div>'
            f'<div class="metric-row"><span>调制指数 kp</span><span class="metric-value">{pm_kp:.2f} rad</span></div>'
            f'<div class="metric-row"><span>近似带宽 B</span><span class="metric-value">{2 * (pm_kp + 1) * pm_fm:.1f} Hz</span></div>'
            f'<div class="metric-row"><span>状态</span><span class="metric-ok">正常</span></div>'
            f'</div>',
            unsafe_allow_html=True,
        )
    with pm_right:
        pm_html = build_wave_html("PM", pm_Am, pm_fm, pm_kp, pm_Ac, pm_fc)
        st.components.v1.html(pm_html, height=600)
        st.markdown(
            "<span style='color:red'>■ 消息信号</span>&nbsp;&nbsp;&nbsp;"
            "<span style='color:green'>■ 载波</span>&nbsp;&nbsp;&nbsp;"
            "<span style='color:blue'>■ 已调信号</span>",
            unsafe_allow_html=True,
        )
        code_str = f"""# 相位调制 (PM) 独立可运行脚本
import numpy as np
import matplotlib.pyplot as plt

# 中文显示设置
plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False

# 参数（当前滑块值）
Am = {pm_Am}
fm = {pm_fm}
kp = {pm_kp}
Ac = {pm_Ac}
fc = {pm_fc}

# 时间轴
t = np.linspace(0, 1, 3000)

# 消息信号、载波、PM 已调信号
message = Am * np.cos(2 * np.pi * fm * t)
carrier = Ac * np.cos(2 * np.pi * fc * t)
pm_sig = Ac * np.cos(2 * np.pi * fc * t + kp * np.cos(2 * np.pi * fm * t))

# 绘图
fig, ax = plt.subplots(figsize=(10, 3.8), dpi=100)
fig.patch.set_facecolor('white')
ax.set_facecolor('white')
ax.plot(t, message, color='red', label='消息信号', linewidth=1.2)
ax.plot(t, carrier, color='green', label='载波', linewidth=1.2)
ax.plot(t, pm_sig, color='blue', label='已调信号', linewidth=1.2)
ax.set_xlabel('时间 (s)')
ax.set_ylabel('幅度')
ax.set_xlim(0, 1)
ax.set_ylim(-6, 6)
ax.grid(True, color='lightgray', alpha=0.25)
ax.tick_params(labelsize=9)
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)
ax.legend(frameon=False, loc='upper right')
plt.show()
"""
        with st.expander("📄 查看生成此波形的 Python 代码", expanded=False):
            st.code(code_str, language="python")
    st.caption("提示：相位偏移为 0 时已调信号退化为纯载波")