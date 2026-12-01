"""Visual identity: CSS + Plotly styling for the dashboard."""
PALETTE = ["#8B5CF6", "#06B6D4", "#F43F5E", "#F59E0B", "#22C55E", "#3B82F6", "#EC4899", "#14B8A6"]
SEQ = [[0, "#1E1B4B"], [0.5, "#7C3AED"], [1, "#22D3EE"]]

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');
html, body, [class*="css"] { font-family: 'Inter', sans-serif; }
#MainMenu, footer, header[data-testid="stHeader"] { visibility: hidden; height: 0; }
.block-container { padding-top: 1.2rem; padding-bottom: 3rem; max-width: 1450px; }
.stApp { background: radial-gradient(1200px 500px at 8% -10%, rgba(139,92,246,.18), transparent 60%),
                     radial-gradient(900px 480px at 100% 0%, rgba(6,182,212,.14), transparent 55%), #0B0F19; }
section[data-testid="stSidebar"] { background: #0E1424; border-right: 1px solid rgba(255,255,255,.06); }

.hero { padding: 26px 30px; border-radius: 20px; margin-bottom: 18px;
        background: linear-gradient(120deg, rgba(139,92,246,.30), rgba(6,182,212,.18) 60%, rgba(244,63,94,.12));
        border: 1px solid rgba(255,255,255,.10); box-shadow: 0 10px 40px rgba(0,0,0,.35); }
.hero h1 { margin: 0; font-size: 2.1rem; font-weight: 800; letter-spacing: -.02em;
           background: linear-gradient(90deg,#fff,#C4B5FD 45%,#67E8F9); -webkit-background-clip: text; -webkit-text-fill-color: transparent; }
.hero p { margin: 6px 0 0; color: #A5B4CF; font-size: .98rem; }
.tag { display:inline-block; padding: 3px 11px; margin: 10px 6px 0 0; border-radius: 999px; font-size: .72rem; font-weight: 600;
       background: rgba(255,255,255,.07); border: 1px solid rgba(255,255,255,.12); color: #CBD5E1; }

.kpi { background: linear-gradient(160deg, rgba(255,255,255,.06), rgba(255,255,255,.02)); border: 1px solid rgba(255,255,255,.09);
       border-radius: 16px; padding: 16px 18px; height: 100%; backdrop-filter: blur(6px); transition: transform .15s, border-color .15s; }
.kpi:hover { transform: translateY(-3px); border-color: rgba(139,92,246,.6); }
.kpi .l { font-size: .74rem; text-transform: uppercase; letter-spacing: .08em; color: #8EA0BE; font-weight: 600; }
.kpi .v { font-size: 1.85rem; font-weight: 800; color: #F8FAFC; margin: 4px 0 2px; letter-spacing: -.02em; }
.kpi .d { font-size: .8rem; font-weight: 600; }
.up { color: #22C55E; } .down { color: #F43F5E; } .flat { color: #8EA0BE; }

.sec { font-size: 1.15rem; font-weight: 700; margin: 22px 0 4px; color: #F1F5F9; }
.sub { color: #8EA0BE; font-size: .86rem; margin-bottom: 10px; }

.insight { border-left: 3px solid #8B5CF6; background: rgba(139,92,246,.08); padding: 10px 14px; border-radius: 0 12px 12px 0;
           margin: 6px 0; font-size: .92rem; color: #E2E8F0; }
.pill { display:inline-block; padding: 2px 10px; border-radius: 999px; font-size: .72rem; font-weight: 700; }
.pill.g { background: rgba(34,197,94,.15); color:#4ADE80; } .pill.r { background: rgba(244,63,94,.15); color:#FB7185; }
.pill.a { background: rgba(245,158,11,.15); color:#FBBF24; } .pill.b { background: rgba(6,182,212,.15); color:#22D3EE; }
.pill.p { background: rgba(139,92,246,.18); color:#C4B5FD; }

.plan { background: linear-gradient(160deg, rgba(255,255,255,.06), rgba(255,255,255,.015)); border: 1px solid rgba(255,255,255,.09);
        border-radius: 16px; padding: 16px; margin-bottom: 14px; min-height: 215px; }
.plan .day { font-size:.72rem; letter-spacing:.1em; text-transform:uppercase; color:#8EA0BE; font-weight:700; }
.plan .topic { font-size:1.2rem; font-weight:800; margin: 4px 0 8px; color:#F8FAFC; }
.plan .meta { margin-bottom: 8px; }
.plan .why { font-size:.8rem; color:#94A3B8; margin-top:8px; }
.plan .vc { font-size:1.35rem; font-weight:800; color:#67E8F9; }
.plan .rng { font-size:.75rem; color:#8EA0BE; }

.stTabs [data-baseweb="tab-list"] { gap: 6px; background: rgba(255,255,255,.04); padding: 6px; border-radius: 14px; }
.stTabs [data-baseweb="tab"] { height: 40px; border-radius: 10px; padding: 0 16px; font-weight: 600; color: #94A3B8; }
.stTabs [aria-selected="true"] { background: linear-gradient(90deg,#7C3AED,#0891B2); color: #fff !important; }
.stTabs [data-baseweb="tab-highlight"], .stTabs [data-baseweb="tab-border"] { display: none; }
div[data-testid="stDataFrame"] { border-radius: 14px; overflow: hidden; border: 1px solid rgba(255,255,255,.08); }
.stDownloadButton button, .stButton button { border-radius: 10px; font-weight: 600; border: 1px solid rgba(255,255,255,.15); }
</style>
"""


def style_fig(fig, h=380, legend=True):
    fig.update_layout(
        height=h, margin=dict(l=10, r=10, t=48, b=10), paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Inter, sans-serif", color="#CBD5E1", size=12), colorway=PALETTE,
        title=dict(font=dict(size=15, color="#F1F5F9"), x=0.01), showlegend=legend, hovermode="closest",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1, bgcolor="rgba(0,0,0,0)"),
        hoverlabel=dict(bgcolor="#1E293B", font_size=12, bordercolor="#334155"))
    fig.update_xaxes(gridcolor="rgba(255,255,255,.06)", zerolinecolor="rgba(255,255,255,.1)", linecolor="rgba(255,255,255,.1)")
    fig.update_yaxes(gridcolor="rgba(255,255,255,.06)", zerolinecolor="rgba(255,255,255,.1)", linecolor="rgba(255,255,255,.1)")
    return fig
