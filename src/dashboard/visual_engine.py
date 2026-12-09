"""IntrinsicIQ — Interactive visual experience."""

import streamlit as st
import streamlit.components.v1 as components


def apply_visual_theme():

    st.markdown("""
    <style>

    .stApp {
        background:
            radial-gradient(ellipse at 15% 10%,
                rgba(8,145,178,.12), transparent 40%),
            radial-gradient(ellipse at 85% 25%,
                rgba(124,58,237,.12), transparent 40%),
            #060B16 !important;
    }

    section[data-testid="stSidebar"] {
        background: linear-gradient(
            180deg, #101B30, #060B16
        ) !important;
        border-right: 1px solid rgba(34,211,238,.18);
    }

    [data-testid="stMetric"] {
        background: linear-gradient(
            135deg,
            rgba(16,27,48,.95),
            rgba(8,17,33,.85)
        ) !important;
        border: 1px solid rgba(34,211,238,.18);
        border-radius: 16px;
        padding: 22px;
        transition: transform .3s ease,
                    box-shadow .3s ease,
                    border-color .3s ease;
    }

    [data-testid="stMetric"]:hover {
        transform: translateY(-5px);
        border-color: #22D3EE;
        box-shadow: 0 8px 35px rgba(34,211,238,.16);
    }

    [data-testid="stMetricValue"] {
        color: #F1F5F9 !important;
        font-size: 2rem !important;
    }

    [data-testid="stMetricLabel"] {
        color: #94A3B8 !important;
    }

    [data-baseweb="tab-list"] {
        gap: 8px;
        background: rgba(16,27,48,.7);
        padding: 8px;
        border-radius: 14px;
    }

    [data-baseweb="tab"] {
        color: #CBD5E1 !important;
        border-radius: 10px;
        transition: all .25s ease;
        padding: 12px !important;
    }

    [data-baseweb="tab"]:hover {
        background: rgba(34,211,238,.12);
        color: #67E8F9 !important;
    }

    [data-baseweb="tab"][aria-selected="true"] {
        background: rgba(34,211,238,.16);
        color: #22D3EE !important;
    }

    [data-baseweb="tab-highlight"] {
        background: #22D3EE !important;
    }

    .stButton button {
        background: linear-gradient(
            110deg, #0891B2, #4F46E5
        ) !important;
        color: white !important;
        border: none;
        border-radius: 10px;
        transition: all .25s ease;
    }

    .stButton button:hover {
        box-shadow: 0 0 24px rgba(34,211,238,.35);
        transform: translateY(-2px);
    }

    [data-testid="stPlotlyChart"] {
        border: 1px solid rgba(148,163,184,.12);
        border-radius: 16px;
        overflow: hidden;
    }

    @media (prefers-reduced-motion: reduce) {
        * {
            animation: none !important;
            transition: none !important;
        }
    }

    </style>
    """, unsafe_allow_html=True)


def render_intelligence_hero():

    components.html("""
    <!DOCTYPE html>
    <html>
    <head>
    <style>

    * { box-sizing: border-box; }

    body {
        margin: 0;
        font-family: Inter, Arial, sans-serif;
        color: #F1F5F9;
    }

    .hero {
        position: relative;
        height: 340px;
        overflow: hidden;
        border-radius: 22px;
        border: 1px solid rgba(34,211,238,.25);
        background: linear-gradient(
            120deg, #07111F, #101B36, #100D28
        );
    }

    canvas {
        position: absolute;
        inset: 0;
        width: 100%;
        height: 100%;
    }

    .content {
        position: relative;
        z-index: 2;
        padding: 48px;
        pointer-events: none;
    }

    .eyebrow {
        color: #67E8F9;
        font-size: 11px;
        letter-spacing: 4px;
        font-weight: 600;
    }

    h1 {
        font-size: clamp(38px, 6vw, 76px);
        margin: 18px 0 8px;
        letter-spacing: -3px;
        line-height: 1;
    }

    h1 span {
        background: linear-gradient(
            90deg, #22D3EE, #818CF8, #C084FC
        );
        background-clip: text;
        -webkit-background-clip: text;
        color: transparent;
    }

    p {
        color: #CBD5E1;
        font-size: 15px;
        line-height: 1.7;
        max-width: 480px;
    }

    .status {
        display: inline-flex;
        align-items: center;
        gap: 10px;
        padding: 9px 15px;
        border-radius: 30px;
        border: 1px solid rgba(34,211,238,.25);
        background: rgba(6,11,22,.7);
        color: #67E8F9;
        font-size: 11px;
        letter-spacing: 1.5px;
    }

    .dot {
        width: 7px;
        height: 7px;
        border-radius: 50%;
        background: #22D3EE;
        box-shadow: 0 0 12px #22D3EE;
        animation: pulse 2s infinite;
    }

    @keyframes pulse {
        50% { opacity: .35; }
    }

    @media(max-width:600px) {
        .content { padding: 30px 22px; }
        h1 { letter-spacing: -1px; }
    }

    </style>
    </head>

    <body>
    <div class="hero">

        <canvas id="network"></canvas>

        <div class="content">
            <div class="eyebrow">
                FINANCIAL INTELLIGENCE SYSTEM
            </div>

            <h1>Intrinsic<span>IQ</span></h1>

            <p>
                Discover the intersection of fundamental
                valuation, predictive intelligence and
                quantitative financial research.
            </p>

            <div class="status">
                <span class="dot"></span>
                HISTORICAL RESEARCH WORKSPACE
            </div>
        </div>

    </div>

    <script>

    const canvas = document.getElementById("network");
    const ctx = canvas.getContext("2d");
    const reduced = matchMedia(
        "(prefers-reduced-motion: reduce)"
    ).matches;

    let w, h, particles;
    let mouse = {x: -1000, y: -1000};

    function resize() {

        const bounds = canvas.getBoundingClientRect();
        const dpr = Math.min(devicePixelRatio || 1, 2);

        w = bounds.width;
        h = bounds.height;

        canvas.width = w * dpr;
        canvas.height = h * dpr;

        ctx.setTransform(dpr, 0, 0, dpr, 0, 0);

        particles = Array.from(
            {length: 83},
            (_, i) => ({
                x: Math.random() * w,
                y: Math.random() * h,
                vx: (Math.random() - .5) * .45,
                vy: (Math.random() - .5) * .45,
                r: Math.random() * 1.8 + .7,
                color: i % 3 === 0
                    ? "167,139,250"
                    : "34,211,238"
            })
        );
    }

    canvas.addEventListener("pointermove", e => {
        const rect = canvas.getBoundingClientRect();
        mouse.x = e.clientX - rect.left;
        mouse.y = e.clientY - rect.top;
    });

    canvas.addEventListener("pointerleave", () => {
        mouse.x = -1000;
        mouse.y = -1000;
    });

    function draw() {

        ctx.clearRect(0, 0, w, h);

        for (let i = 0; i < particles.length; i++) {

            const p = particles[i];

            if (!reduced) {

                p.x += p.vx;
                p.y += p.vy;

                if (p.x < 0 || p.x > w) p.vx *= -1;
                if (p.y < 0 || p.y > h) p.vy *= -1;

                const dx = mouse.x - p.x;
                const dy = mouse.y - p.y;
                const d = Math.hypot(dx, dy);

                if (d < 140 && d > 1) {
                    p.x -= dx / d * .6;
                    p.y -= dy / d * .6;
                }
            }

            for (let j = i + 1; j < particles.length; j++) {

                const q = particles[j];
                const d = Math.hypot(p.x-q.x, p.y-q.y);

                if (d < 115) {

                    ctx.beginPath();
                    ctx.moveTo(p.x, p.y);
                    ctx.lineTo(q.x, q.y);
                    ctx.strokeStyle =
                        `rgba(34,211,238,${.22*(1-d/115)})`;
                    ctx.stroke();
                }
            }

            ctx.beginPath();
            ctx.arc(p.x, p.y, p.r, 0, Math.PI*2);
            ctx.fillStyle = `rgba(${p.color},.8)`;
            ctx.shadowBlur = 10;
            ctx.shadowColor = `rgb(${p.color})`;
            ctx.fill();
            ctx.shadowBlur = 0;
        }

        if (!reduced) requestAnimationFrame(draw);
    }

    resize();
    draw();

    window.addEventListener("resize", () => {
        resize();
        if (reduced) draw();
    });

    </script>
    </body>
    </html>
    """, height=355)
