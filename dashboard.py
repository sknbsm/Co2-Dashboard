"""CO2 emissions and climate vulnerability – dashboard layout, charts and callbacks.

Linked selection
----------------
Clicking a country on the map, the wealth chart or the vulnerability chart writes
its ISO3 code into dcc.Store(id="selected-country"). Every chart reads that store
and highlights the country (black outline / ring, other countries faded); the
line charts switch to that country's history. Click again or "Clear" to reset.

Years
-----
The sources cover different years (GDP until 2022, ND-GAIN 1995–2024,
temperature from 1961). Each chart therefore shows the latest year that has data
up to the slider's year, and its title says which year that is.
"""
import os

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from dash import Dash, Input, Output, State, ctx, dcc, html, no_update
from plotly.subplots import make_subplots

from paths import resource_path

# ---------------------------------------------------------------------------
# Visual constants
# ---------------------------------------------------------------------------
_TOPOJSON_DIR = resource_path("assets", "topojson")
GRAPH_CONFIG = {"displaylogo": False}
if os.path.exists(os.path.join(_TOPOJSON_DIR, "world_110m.json")):
    GRAPH_CONFIG["topojsonURL"] = "/assets/topojson/"  # map works offline

INK = "#191919"          # text + the "selected country" highlight
INK_2 = "#666666"        # axis labels, secondary text
GRID = "#ececec"
REFERENCE = "#9c9c9c"    # world median / reference lines
DIMMED = 0.15            # opacity of non-selected countries

# Continents keep the same colour in every chart (colourblind-validated palette).
CONTINENTS = ["Asia", "Europe", "Africa", "North America", "South America", "Oceania"]
CONTINENT_COLORS = dict(zip(CONTINENTS, ["#257de0", "#f47230", "#00b894",
                                         "#f2a600", "#ee7fac", "#008a17"]))

BLUES = ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]
ORANGES = ["#fde3d3", "#fbc4a3", "#f8a06f", "#f47230", "#d95a1a", "#ad4310", "#7a2e08"]
DIVERGING = ["#0e3d7e", "#338ced", "#9dc8f7", "#efefef", "#f8a06f", "#d95a1a", "#7a2e08"]

# Map metrics: label, unit, colour scale, log colour scale?
MAP_METRICS = {
    "co2": ("CO₂ emissions", "Mt", BLUES, True),
    "co2_per_capita": ("CO₂ per capita", "t per person", BLUES, True),
    "cumulative_co2": ("Cumulative CO₂ since 1750", "Mt", BLUES, True),
    "temp_change": ("Temperature change vs. 1951–1980", "°C", DIVERGING, False),
    "vulnerability": ("Climate vulnerability (ND-GAIN)", "0 = low, 1 = high", ORANGES, False),
}

YEAR_MIN, YEAR_MAX, YEAR_DEFAULT = 1961, 2024, 2022


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------
def load_data() -> pd.DataFrame:
    df = pd.read_csv(resource_path("data", "climate_master.csv"))
    df = df[df["continent"].isin(CONTINENTS)].rename(columns={"iso_code": "iso3"})
    return df[df["year"] >= 1900]


def latest_year(df: pd.DataFrame, cols: list, year: int, min_countries: int = 50) -> int:
    """Latest year <= `year` in which at least `min_countries` have all `cols`."""
    counts = df.dropna(subset=cols).groupby("year").size()
    ok = counts[counts >= min_countries].index
    before = ok[ok <= year]
    return int(before.max()) if len(before) else int(ok.min())


def key_findings(df: pd.DataFrame) -> list:
    """A few headline numbers computed from the data (shown as tiles at the top)."""
    y = latest_year(df, ["co2"], YEAR_MAX)
    top = df[df["year"] == y].nlargest(1, "co2").iloc[0]
    cum = df[df["year"] == y].nlargest(1, "cumulative_co2").iloc[0]

    t = df.dropna(subset=["temp_change"])
    early = t[t["year"].between(1961, 1970)].groupby("iso3")["temp_change"].mean().median()
    late = t[t["year"].between(2015, 2024)].groupby("iso3")["temp_change"].mean().median()

    yv = latest_year(df, ["co2_per_capita", "vulnerability"], 2022)
    v = df[df["year"] == yv].dropna(subset=["co2_per_capita", "vulnerability"])
    # Spearman rank correlation = Pearson correlation of the ranks (avoids needing scipy)
    rho = v["co2_per_capita"].rank().corr(v["vulnerability"].rank())

    return [
        (f"{top['country']}", f"largest emitter in {y} ({top['co2']:,.0f} Mt CO₂)"),
        (f"{cum['country']}", f"largest historical emitter ({cum['cumulative_co2'] / 1000:,.0f} Gt since 1750)"),
        (f"+{late - early:.1f} °C", "median warming on land, 1960s → 2015–2024"),
        (f"ρ = {rho:.2f}", f"CO₂ per capita vs. vulnerability, {yv} ({len(v)} countries): "
                           "lower emitters are more vulnerable"),
    ]


# ---------------------------------------------------------------------------
# Figure helpers
# ---------------------------------------------------------------------------
def style(fig: go.Figure, title: str) -> go.Figure:
    fig.update_layout(
        template="plotly_white",
        title=dict(text=title, x=0.01, font=dict(size=14, color=INK)),
        font=dict(family="Segoe UI, Helvetica, Arial, sans-serif", size=11, color=INK_2),
        margin=dict(l=55, r=15, t=40, b=40),
        legend=dict(title=None, font=dict(size=10)),
        uirevision="keep",  # keep zoom/pan when the figure is redrawn
        clickmode="event",
        hoverlabel=dict(font_size=11),
    )
    fig.update_xaxes(gridcolor=GRID, zeroline=False)
    fig.update_yaxes(gridcolor=GRID, zeroline=False)
    return fig


CO2_PC_TICKS = dict(tickvals=[0.03, 0.1, 0.3, 1, 3, 10, 30], ticktext=["0.03", "0.1", "0.3", "1", "3", "10", "30"])
GDP_TICKS = dict(tickvals=[1000, 3000, 10000, 30000, 100000], ticktext=["$1k", "$3k", "$10k", "$30k", "$100k"])


def log_ticks(lo: float, hi: float):
    exps = range(int(np.floor(lo)), int(np.ceil(hi)) + 1)
    vals = [e for e in exps]
    text = [f"{10 ** e:,.0f}" if e >= 0 else f"{10 ** e:g}" for e in exps]
    return vals, text


def highlight_scatter(fig: go.Figure, selected):
    """Fade all points except the selected one, which gets a black ring."""
    for tr in fig.data:
        if tr.customdata is None:
            continue
        isos = [c[0] for c in tr.customdata]
        if selected:
            tr.marker.opacity = [1 if i == selected else DIMMED for i in isos]
            tr.marker.line.width = [3 if i == selected else 0.5 for i in isos]
            tr.marker.line.color = [INK if i == selected else "white" for i in isos]
        else:
            tr.marker.opacity = 0.8
            tr.marker.line.width = 0.5
            tr.marker.line.color = "white"
    return fig


# ---------------------------------------------------------------------------
# App
# ---------------------------------------------------------------------------
def create_app() -> Dash:
    df = load_data()
    names = df.drop_duplicates("iso3").set_index("iso3")["country"].to_dict()
    findings = key_findings(df)

    app = Dash(__name__, assets_folder=resource_path("assets"), title="CO2 & Climate Vulnerability")

    def card(graph_id):
        return html.Div(className="card", children=dcc.Graph(
            id=graph_id, config=GRAPH_CONFIG, style={"height": "100%"}))

    app.layout = html.Div(className="page", children=[
        dcc.Store(id="selected-country", data=None),

        html.Div(className="header", children=[
            html.Div([
                html.H1("Who emits CO₂, and who is most vulnerable to climate change?"),
                html.P("Our World in Data · FAOSTAT · ND-GAIN — click any country to follow it through all charts",
                       className="subtitle"),
            ]),
            html.Div(className="tiles", children=[
                html.Div(className="tile", children=[html.Div(big, className="tile-big"),
                                                     html.Div(small, className="tile-small")])
                for big, small in findings
            ]),
        ]),

        html.Div(className="controls", children=[
            html.Div(className="control year", children=[
                html.Label("Year"),
                dcc.Slider(id="year", min=YEAR_MIN, max=YEAR_MAX, step=1, value=YEAR_DEFAULT,
                           marks={y: str(y) for y in (1970, 1990, 2010, YEAR_MAX)},
                           tooltip={"placement": "bottom", "always_visible": False}),
            ]),
            html.Div(className="control", children=[
                html.Label("Map shows"),
                dcc.Dropdown(id="map-metric", clearable=False, value="co2_per_capita",
                             options=[{"label": v[0], "value": k} for k, v in MAP_METRICS.items()]),
            ]),
            html.Div(className="control continents", children=[
                html.Label("Continents"),
                dcc.Checklist(id="continents", options=CONTINENTS, value=CONTINENTS, inline=True),
            ]),
            html.Div(className="control selection", children=[
                html.Span(id="selection-label"),
                html.Button("Clear", id="clear-selection", n_clicks=0),
            ]),
        ]),

        html.Div(className="grid", children=[
            card("map"), card("wealth"), card("trend"), card("vulnerability"),
        ]),
    ])

    # ---- Selection -----------------------------------------------------------
    @app.callback(
        Output("selected-country", "data"),
        Input("map", "clickData"),
        Input("wealth", "clickData"),
        Input("vulnerability", "clickData"),
        Input("clear-selection", "n_clicks"),
        State("selected-country", "data"),
        prevent_initial_call=True,
    )
    def select_country(map_click, wealth_click, vuln_click, _clear, current):
        trigger = ctx.triggered_id
        if trigger == "clear-selection":
            return None
        click = {"map": map_click, "wealth": wealth_click, "vulnerability": vuln_click}.get(trigger)
        if not click:
            return no_update
        point = click["points"][0]
        iso = point.get("location") or (point.get("customdata") or [None])[0]
        if not iso:
            return no_update
        return None if iso == current else iso  # clicking the same country again deselects

    @app.callback(Output("selection-label", "children"), Output("clear-selection", "style"),
                  Input("selected-country", "data"))
    def show_selection(iso):
        if not iso:
            return "No country selected", {"visibility": "hidden"}
        return html.Span(["Selected: ", html.B(names.get(iso, iso))]), {}

    # ---- Map -----------------------------------------------------------------
    @app.callback(Output("map", "figure"),
                  Input("year", "value"), Input("map-metric", "value"),
                  Input("continents", "value"), Input("selected-country", "data"))
    def update_map(year, metric, continents, selected):
        label, unit, scale, use_log = MAP_METRICS[metric]
        y = latest_year(df, [metric], year)
        d = df[(df["year"] == y) & df["continent"].isin(continents)].dropna(subset=[metric])
        if use_log:
            d = d[d[metric] > 0]
        z = np.log10(d[metric]) if use_log else d[metric]

        colorbar = dict(title=dict(text=unit, font=dict(size=10)), thickness=10, len=0.8)
        zmin = zmax = zmid = None
        if use_log:
            colorbar["tickvals"], colorbar["ticktext"] = log_ticks(z.min(), z.max())
        elif metric == "temp_change":
            zmax = float(np.nanpercentile(np.abs(d[metric]), 98)); zmin, zmid = -zmax, 0

        is_sel = (d["iso3"] == selected).tolist()
        fig = go.Figure(go.Choropleth(
            locations=d["iso3"], z=z, zmin=zmin, zmax=zmax, zmid=zmid,
            colorscale=scale, colorbar=colorbar,
            customdata=np.stack([d["country"], d[metric]], axis=-1),
            hovertemplate=f"<b>%{{customdata[0]}}</b><br>{label}: %{{customdata[1]:,.2f}} {unit}<extra></extra>",
            marker_line_width=[2.5 if s else 0.3 for s in is_sel],
            marker_line_color=[INK if s else "white" for s in is_sel],
        ))
        fig.update_geos(showframe=False, showcoastlines=False, projection_type="natural earth",
                        showcountries=False, landcolor="#f2f2f2", showland=True, lataxis_range=[-58, 85])
        style(fig, f"{label}, {y}")
        fig.update_layout(margin=dict(l=0, r=0, t=40, b=0))
        return fig

    # ---- Wealth vs. emissions -------------------------------------------------
    @app.callback(Output("wealth", "figure"),
                  Input("year", "value"), Input("continents", "value"), Input("selected-country", "data"))
    def update_wealth(year, continents, selected):
        cols = ["gdp_per_capita", "co2_per_capita", "population"]
        y = latest_year(df, cols, year)
        d = df[(df["year"] == y) & df["continent"].isin(continents)].dropna(subset=cols)
        d = d[d["co2_per_capita"] > 0]
        fig = px.scatter(
            d, x="gdp_per_capita", y="co2_per_capita", size="population", size_max=40,
            color="continent", color_discrete_map=CONTINENT_COLORS,
            category_orders={"continent": CONTINENTS},
            log_x=True, log_y=True, custom_data=["iso3", "country", "population"],
            labels={"gdp_per_capita": "GDP per capita (int. $, log)",
                    "co2_per_capita": "CO₂ per capita (t, log)"},
        )
        fig.update_traces(hovertemplate="<b>%{customdata[1]}</b><br>GDP per capita: $%{x:,.0f}"
                                        "<br>CO₂ per capita: %{y:.2f} t<br>Population: %{customdata[2]:,.0f}"
                                        "<extra></extra>")
        highlight_scatter(fig, selected)
        fig.update_xaxes(**GDP_TICKS)
        fig.update_yaxes(**CO2_PC_TICKS)
        return style(fig, f"Wealth vs. CO₂ per capita, {y} (bubble size = population)")

    # ---- Trends over time ---------------------------------------------------
    @app.callback(Output("trend", "figure"),
                  Input("year", "value"), Input("continents", "value"), Input("selected-country", "data"))
    def update_trend(year, continents, selected):
        d = df[df["year"].between(YEAR_MIN, YEAR_MAX)]
        fig = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.08,
                            subplot_titles=("CO₂ per capita (t)", "Temperature change vs. 1951–1980 (°C)"))

        def add(series_by_year, name, color, width, dash=None, legend=True):
            for row, col in ((1, "co2_per_capita"), (2, "temp_change")):
                s = series_by_year[col].dropna()
                fig.add_trace(go.Scatter(
                    x=s.index, y=s.values, name=name, legendgroup=name, showlegend=legend and row == 1,
                    mode="lines", line=dict(color=color, width=width, dash=dash),
                    hovertemplate=f"{name}: %{{y:.2f}}<extra></extra>"), row=row, col=1)

        if selected:
            c = d[d["iso3"] == selected].set_index("year")
            cont = c["continent"].iloc[0] if len(c) else None
            add(d.groupby("year")[["co2_per_capita", "temp_change"]].median(), "World median", REFERENCE, 1.5, "dot")
            if cont:
                add(d[d["continent"] == cont].groupby("year")[["co2_per_capita", "temp_change"]].median(),
                    f"{cont} median", CONTINENT_COLORS[cont], 1.5)
            add(c, names.get(selected, selected), INK, 2.5)
            title = f"{names.get(selected, selected)} over time"
        else:
            for cont in [c for c in CONTINENTS if c in continents]:
                add(d[d["continent"] == cont].groupby("year")[["co2_per_capita", "temp_change"]].median(),
                    cont, CONTINENT_COLORS[cont], 1.8)
            add(d.groupby("year")[["co2_per_capita", "temp_change"]].median(), "World median", INK, 2.2, "dot")
            title = "Medians by continent over time (click a country for its own history)"

        fig.add_vline(x=year, line=dict(color=REFERENCE, width=1, dash="dash"))
        fig.add_hline(y=0, line=dict(color=REFERENCE, width=1), row=2, col=1)
        style(fig, title)
        fig.update_layout(hovermode="x unified", margin=dict(b=55),
                          legend=dict(orientation="h", yanchor="top", y=-0.1, x=0))
        fig.update_annotations(font=dict(size=11, color=INK_2), x=0, xanchor="left")
        return fig

    # ---- Emissions vs. vulnerability ------------------------------------------
    @app.callback(Output("vulnerability", "figure"),
                  Input("year", "value"), Input("continents", "value"), Input("selected-country", "data"))
    def update_vulnerability(year, continents, selected):
        cols = ["co2_per_capita", "vulnerability"]
        y = latest_year(df, cols, year)
        all_y = df[df["year"] == y].dropna(subset=cols)
        all_y = all_y[all_y["co2_per_capita"] > 0]
        d = all_y[all_y["continent"].isin(continents)]
        fig = px.scatter(
            d, x="co2_per_capita", y="vulnerability", color="continent",
            color_discrete_map=CONTINENT_COLORS, category_orders={"continent": CONTINENTS},
            log_x=True, custom_data=["iso3", "country", "readiness"],
            labels={"co2_per_capita": "CO₂ per capita (t, log)",
                    "vulnerability": "Vulnerability (higher = worse)"},
        )
        fig.update_traces(marker_size=9, hovertemplate="<b>%{customdata[1]}</b><br>CO₂ per capita: %{x:.2f} t"
                                                       "<br>Vulnerability: %{y:.3f}<br>Readiness: %{customdata[2]:.3f}"
                                                       "<extra></extra>")
        highlight_scatter(fig, selected)
        fig.update_xaxes(**CO2_PC_TICKS)

        # Median reference lines (over all countries) split the chart into quadrants.
        mx, my = all_y["co2_per_capita"].median(), all_y["vulnerability"].median()
        fig.add_vline(x=mx, line=dict(color=REFERENCE, width=1, dash="dash"))
        fig.add_hline(y=my, line=dict(color=REFERENCE, width=1, dash="dash"))
        fig.add_annotation(text="low emissions,<br>high vulnerability", xref="paper", yref="paper",
                           x=0.01, y=0.99, xanchor="left", yanchor="top", showarrow=False,
                           font=dict(size=10, color=INK_2), align="left")
        fig.add_annotation(text="high emissions,<br>low vulnerability", xref="paper", yref="paper",
                           x=0.99, y=0.01, xanchor="right", yanchor="bottom", showarrow=False,
                           font=dict(size=10, color=INK_2), align="right")
        return style(fig, f"CO₂ per capita vs. climate vulnerability, {y} (dashed = medians)")

    return app
