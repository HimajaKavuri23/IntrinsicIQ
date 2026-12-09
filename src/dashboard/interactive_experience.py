"""IntrinsicIQ interactive financial intelligence components."""

import json
import numpy as np
import pandas as pd
import streamlit as st
import streamlit.components.v1 as components
import plotly.graph_objects as go


def render_market_universe(dataset):

    latest = (
        dataset.sort_values("Observation_Date")
        .groupby("Ticker")
        .tail(1)
    )

    records = latest[[
        "Ticker", "Sector", "Market_Cap",
        "Adaptive_Valuation_Gap", "Observation_Date"
    ]].copy()

    records["Market_Cap"] /= 1e9

    payload = records.to_json(orient="records")

    html = """
    <style>
    * {box-sizing:border-box}
    body {
        margin:0;
        color:#e2e8f0;
        font-family:Arial,sans-serif;
    }
    .universe {
        position:relative;
        background:radial-gradient(
            ellipse at center,#152743,#050914 75%
        );
        border:1px solid #243b55;
        border-radius:22px;
        overflow:hidden;
        height:590px;
    }
    canvas {
        width:100%;
        height:100%;
        display:block;
        cursor:crosshair;
    }
    .heading {
        position:absolute;
        top:22px;
        left:25px;
        pointer-events:none;
    }
    .heading small {
        color:#67e8f9;
        letter-spacing:3px;
    }
    .heading h2 {
        font-size:27px;
        margin:10px 0;
    }
    .details {
        position:absolute;
        bottom:18px;
        left:18px;
        right:18px;
        background:rgba(7,15,30,.92);
        backdrop-filter:blur(20px);
        border:1px solid #31516a;
        border-radius:14px;
        padding:18px;
        line-height:1.7;
        font-size:13px;
    }
    button {
        position:absolute;
        right:20px;
        top:20px;
        background:#14243a;
        color:#67e8f9;
        border:1px solid #31516a;
        border-radius:9px;
        padding:10px 16px;
        cursor:pointer;
    }
    </style>

    <div class="universe">
        <canvas id="market"></canvas>

        <div class="heading">
            <small>MARKET CONSTELLATION</small>
            <h2>Explore the financial universe</h2>
        </div>

        <button id="pause">Pause motion</button>

        <div class="details" id="details">
            Select a company node to inspect its historical
            market capitalization and valuation gap.
            Node size represents market capitalization.
        </div>
    </div>

    <script>
    const data = __DATA__;
    const canvas = document.getElementById("market");
    const ctx = canvas.getContext("2d");
    const details = document.getElementById("details");

    const sectors = [...new Set(data.map(d=>d.Sector))];

    const colors = [
        "#22d3ee","#818cf8","#34d399","#fbbf24",
        "#f472b6","#60a5fa","#c084fc","#fb923c",
        "#a3e635","#94a3b8","#f87171"
    ];

    let w,h,nodes=[];
    let selected=null;
    let running=!matchMedia(
        "(prefers-reduced-motion: reduce)"
    ).matches;
    let angle=0;
    let frame=null;

    function resize(){
        const r=canvas.getBoundingClientRect();
        const dpr=Math.min(devicePixelRatio||1,2);

        w=r.width;
        h=r.height;

        canvas.width=w*dpr;
        canvas.height=h*dpr;

        ctx.setTransform(dpr,0,0,dpr,0,0);

        nodes=data.map((d,i)=>{
            const sector=sectors.indexOf(d.Sector);
            const peers=data.filter(
                x=>x.Sector===d.Sector
            );
            const position=peers.indexOf(d);

            return {
                ...d,
                sector,
                phase:position*2.39996,
                orbit:18+Math.sqrt(position+1)*14,
                radius:Math.max(
                    4,Math.min(14,
                    Math.sqrt(d.Market_Cap)*.24)
                )
            };
        });
    }

    function draw(){
        ctx.clearRect(0,0,w,h);

        if(running) angle+=.002;

        const cx=w/2;
        const cy=h*.48;
        const rx=w*.33;
        const ry=h*.27;

        sectors.forEach((s,i)=>{
            const a=i/sectors.length*Math.PI*2;
            const x=cx+Math.cos(a)*rx;
            const y=cy+Math.sin(a)*ry;

            ctx.beginPath();
            ctx.moveTo(cx,cy);
            ctx.lineTo(x,y);
            ctx.strokeStyle="#29445a";
            ctx.stroke();

            ctx.fillStyle=colors[i%colors.length];
            ctx.font="10px Arial";
            ctx.textAlign="center";
            ctx.fillText(
                s.replaceAll("_"," "),x,y-42
            );
        });

        const glow=ctx.createRadialGradient(
            cx,cy,5,cx,cy,65
        );
        glow.addColorStop(0,"#67e8f9");
        glow.addColorStop(.2,"#0891b288");
        glow.addColorStop(1,"#0891b200");

        ctx.fillStyle=glow;
        ctx.fillRect(cx-65,cy-65,130,130);

        ctx.fillStyle="#e2e8f0";
        ctx.font="bold 15px Arial";
        ctx.textAlign="center";
        ctx.fillText("IQ",cx,cy+5);

        nodes.forEach(n=>{
            const a=n.sector/sectors.length*Math.PI*2;
            const sx=cx+Math.cos(a)*rx;
            const sy=cy+Math.sin(a)*ry;

            n.x=sx+Math.cos(n.phase+angle)*n.orbit;
            n.y=sy+Math.sin(n.phase+angle)*n.orbit*.7;

            const color=colors[n.sector%colors.length];

            ctx.beginPath();
            ctx.moveTo(sx,sy);
            ctx.lineTo(n.x,n.y);
            ctx.strokeStyle=color+"33";
            ctx.stroke();

            ctx.beginPath();
            ctx.arc(n.x,n.y,n.radius,0,Math.PI*2);

            ctx.shadowBlur=selected===n?25:12;
            ctx.shadowColor=color;
            ctx.fillStyle=color;
            ctx.fill();
            ctx.shadowBlur=0;

            ctx.fillStyle="#e2e8f0";
            ctx.font=selected===n
                ?"bold 12px Arial":"9px Arial";
            ctx.fillText(
                n.Ticker,n.x,n.y-n.radius-5
            );
        });

        if(running) frame=requestAnimationFrame(draw);
    }

    canvas.addEventListener("click",e=>{
        const r=canvas.getBoundingClientRect();
        const x=e.clientX-r.left;
        const y=e.clientY-r.top;

        const candidates=nodes.filter(n=>
            Math.hypot(n.x-x,n.y-y)<n.radius+9
        ).sort((a,b)=>
            Math.hypot(a.x-x,a.y-y)-
            Math.hypot(b.x-x,b.y-y)
        );

        if(!candidates.length)return;

        selected=candidates[0];

        const gap=selected.Adaptive_Valuation_Gap;

        details.textContent=
            selected.Ticker+" | "+
            selected.Sector.replaceAll("_"," ")+
            " | Market cap: $"+
            selected.Market_Cap.toFixed(2)+"B"+
            " | Adaptive valuation gap: "+
            (gap===null?"Unavailable":
            (gap*100).toFixed(2)+"%")+
            " | Historical date: "+
            selected.Observation_Date;

        if(!running)draw();
    });

    const pause=document.getElementById("pause");

    pause.textContent=running?"Pause motion":"Resume motion";

    pause.onclick=()=>{
        running=!running;
        cancelAnimationFrame(frame);
        pause.textContent=running
            ?"Pause motion":"Resume motion";
        draw();
    };

    window.addEventListener("resize",()=>{
        cancelAnimationFrame(frame);
        resize();
        draw();
    });

    resize();
    draw();
    </script>
    """

    components.html(
        html.replace("__DATA__", payload),
        height=605
    )

    st.caption(
        "Each node represents a real research company. "
        "Positions are illustrative sector clusters, "
        "not financial correlations. Values are historical."
    )


def render_portfolio_playback(portfolios, horizon, labels, colors):

    data = portfolios[
        portfolios["Horizon_Months"] == horizon
    ].copy()

    strategies = list(data["Strategy"].unique())

    dates = sorted(data["Exit_Date"].unique())

    initial_date = data["Entry_Date"].min()

    series = {}

    for strategy in strategies:

        group = data[
            data["Strategy"] == strategy
        ].sort_values("Exit_Date")

        series[strategy] = (
            [100000]
            + group["Portfolio_Value"].tolist()
        )

    timeline = [initial_date] + dates

    def traces(end):

        return [
            go.Scatter(
                x=timeline[:end],
                y=series[strategy][:end],
                mode="lines+markers",
                name=labels.get(strategy,strategy),
                line=dict(
                    color=colors.get(
                        labels.get(strategy,strategy),
                        "#94a3b8"
                    ),
                    width=4 if strategy ==
                    "IntrinsicIQ_V1_OLS" else 2
                ),
                fill="tozeroy" if strategy ==
                    "IntrinsicIQ_V1_OLS" else None,
                fillcolor="rgba(45,212,191,.06)"
            )
            for strategy in strategies
        ]

    fig=go.Figure(
        data=traces(1),
        frames=[
            go.Frame(
                data=traces(i+1),
                name=str(i)
            )
            for i in range(len(timeline))
        ]
    )

    maximum=max(max(v) for v in series.values())
    minimum=min(min(v) for v in series.values())

    fig.update_layout(
        template="plotly_dark",
        title="Portfolio Replay | Growth of $100,000",
        height=540,
        paper_bgcolor="#060B16",
        plot_bgcolor="#0B1425",
        font=dict(color="#E2E8F0"),
        xaxis=dict(
            range=[timeline[0],timeline[-1]],
            gridcolor="#17263b"
        ),
        yaxis=dict(
            range=[minimum*.85,maximum*1.08],
            tickprefix="$",
            gridcolor="#17263b"
        ),
        legend=dict(orientation="h",y=-.22),
        margin=dict(t=70,b=100,l=25,r=25),
        updatemenus=[dict(
            type="buttons",
            direction="left",
            x=0,
            y=1.16,
            buttons=[
                dict(
                    label="Play",
                    method="animate",
                    args=[None,dict(
                        frame=dict(duration=650,redraw=True),
                        transition=dict(duration=350),
                        fromcurrent=True
                    )]
                ),
                dict(
                    label="Pause",
                    method="animate",
                    args=[[None],dict(
                        mode="immediate",
                        frame=dict(duration=0,redraw=False)
                    )]
                ),
                dict(
                    label="Reset",
                    method="animate",
                    args=[["0"],dict(
                        mode="immediate",
                        frame=dict(duration=0,redraw=True)
                    )]
                )
            ]
        )],
        sliders=[dict(
            active=0,
            currentvalue=dict(prefix="Period: "),
            steps=[
                dict(
                    label=str(i),
                    method="animate",
                    args=[[str(i)],dict(
                        mode="immediate",
                        frame=dict(duration=0,redraw=True)
                    )]
                )
                for i in range(len(timeline))
            ]
        )]
    )

    st.plotly_chart(
        fig,
        use_container_width=True,
        theme=None,
        config={"displaylogo":False}
    )

    st.caption(
        "Historical simulation using observed holding-period "
        "endpoints. Animation does not represent daily returns."
    )
