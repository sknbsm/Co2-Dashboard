"""
CO2 emissions and climate vulnerability – the dashboard.

This file contains everything you see on the page:
  1. Constants   – colours, map metrics, year range
  2. Data        – loading the CSV and small helper calculations
  3. Helpers     – shared styling and highlighting for the charts
  4. The app     – layout (what is on the page) + callbacks (what happens on interaction)

How Dash works (in one paragraph)
---------------------------------
`app.layout` describes the page once: which controls and charts exist and their ids.
A *callback* is a normal Python function decorated with @app.callback. It says:
"whenever these Inputs change, run this function and put the result into these Outputs".
Dash calls it automatically when the user moves the slider, clicks a chart, etc.,
and sends the new figure to the browser. There is no manual event handling.

Linked selection (the "click a country" feature)
------------------------------------------------
There is one invisible variable on the page: dcc.Store(id="selected-country").
- Clicking a country in the map or a scatter plot writes its ISO3 code (e.g. "AUT") into it.
- Every chart has that store as an Input, so all charts redraw and highlight the country.
This "one shared value, many readers" pattern is what links the charts together.

Years
-----
The sources cover different years (GDP until 2022, ND-GAIN vulnerability 1995–2024,
temperature from 1961). Each chart shows the latest year that has data up to the
slider's year (see latest_year()), and its title states that year.
"""
import os

import numpy as np
import pandas as pd
import plotly.express as px          # quick charts in one call (scatter plots)
import plotly.graph_objects as go    # lower-level building blocks (map, line traces)
from dash import Dash, Input, Output, State, ctx, dcc, html, no_update
from plotly.subplots import make_subplots

from paths import resource_path      # finds files both from source and inside the EXE


# ===========================================================================
# 1. CONSTANTS
# ===========================================================================

# The map needs country outlines ("topojson"). By default Plotly downloads them from
# the internet. We ship them in assets/topojson/ and point Plotly there, so the map
# also works offline (important for the EXE on the grader's machine).
_TOPOJSON_DIR = resource_path("assets", "topojson")
GRAPH_CONFIG = {"displaylogo": False}                 # hide the Plotly logo in the toolbar
if os.path.exists(os.path.join(_TOPOJSON_DIR, "world_110m.json")):
    GRAPH_CONFIG["topojsonURL"] = "/assets/topojson/"

# Neutral colours. The selected country is drawn in near-black (INK) in every chart,
# because black stands out against all continent colours without adding a new hue.
INK = "#191919"          # main text + selected-country highlight
INK_2 = "#666666"        # secondary text (axis labels, notes)
GRID = "#ececec"         # light grid lines, so they don't compete with the data
REFERENCE = "#9c9c9c"    # reference lines (medians, selected year)
DIMMED = 0.15            # opacity of countries that are NOT selected

# Categorical colours: one fixed colour per continent, the same in every chart.
# Fixed (not "next colour in the list") so that filtering continents never repaints
# the others. The palette was checked to stay distinguishable for colour-blind viewers.
CONTINENTS = ["Asia", "Europe", "Africa", "North America", "South America", "Oceania"]
CONTINENT_COLORS = dict(zip(CONTINENTS, ["#257de0", "#f47230", "#00b894",
                                         "#f2a600", "#ee7fac", "#008a17"]))

# Colour scales for the map:
# - Sequential (one hue, light -> dark) for amounts: "more" = darker.
# - Diverging (blue <- grey -> orange) for temperature: below/above a meaningful zero.
BLUES = ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]
ORANGES = ["#fde3d3", "#fbc4a3", "#f8a06f", "#f47230", "#d95a1a", "#ad4310", "#7a2e08"]
DIVERGING = ["#0e3d7e", "#338ced", "#9dc8f7", "#efefef", "#f8a06f", "#d95a1a", "#7a2e08"]

# What the "Map shows" dropdown offers.
# column name -> (label, unit, colour scale, use a log colour scale?)
# Emissions are extremely skewed (China ~12,000 Mt vs. small islands < 1 Mt). On a
# linear scale only 2–3 countries would be dark and everyone else the same pale blue.
# A log scale shows differences across all orders of magnitude.
MAP_METRICS = {
    "co2": ("CO₂ emissions", "Mt", BLUES, True),
    "co2_per_capita": ("CO₂ per capita", "t per person", BLUES, True),
    "cumulative_co2": ("Cumulative CO₂ (all recorded years)", "Mt", BLUES, True),
    "temp_change": ("Warming since the mid-20th century (avg. 1951–1980)", "°C", DIVERGING, False),
    "vulnerability": ("Climate vulnerability (ND-GAIN)", "0 = low, 1 = high", ORANGES, False),
}

# Year slider range. 1961 = first year of the FAOSTAT temperature data.
# Default 2022 = latest year in which ALL variables (incl. GDP) are available.
YEAR_MIN, YEAR_MAX, YEAR_DEFAULT = 1961, 2024, 2022

# Fixed, readable tick labels for the log axes (otherwise Plotly shows "2 5 2 5 ...").
CO2_PC_TICKS = dict(tickvals=[0.03, 0.1, 0.3, 1, 3, 10, 30],
                    ticktext=["0.03", "0.1", "0.3", "1", "3", "10", "30"])
GDP_TICKS = dict(tickvals=[1000, 3000, 10000, 30000, 100000],
                 ticktext=["$1k", "$3k", "$10k", "$30k", "$100k"])


# ===========================================================================
# 2. DATA
# ===========================================================================

def load_data() -> pd.DataFrame:
    """Read the merged CSV (prepared by data_handler.ipynb) and keep only what we plot."""
    df = pd.read_csv(resource_path("data", "climate_master.csv"))
    # Keep the six inhabited continents (drops Antarctica and rows without a continent)
    # and rename the code column to a shorter name used throughout this file.
    df = df[df["continent"].isin(CONTINENTS)].rename(columns={"iso_code": "iso3"})
    # Nothing in the dashboard goes back further than 1900 -> smaller, faster DataFrame.
    return df[df["year"] >= 1900]


def latest_year(df: pd.DataFrame, cols: list, year: int, min_countries: int = 50) -> int:
    """Return the latest year <= `year` in which at least `min_countries` countries
    have values for ALL columns in `cols`.

    Why: the slider can go to 2024, but GDP stops in 2022. Instead of an empty chart,
    the wealth chart then shows 2022 (and says so in its title).
    `min_countries` avoids picking a year where only a handful of countries have data.
    """
    # Number of complete rows per year, e.g. {2021: 164, 2022: 164, 2023: 0 ...}
    counts = df.dropna(subset=cols).groupby("year").size()
    good_years = counts[counts >= min_countries].index
    candidates = good_years[good_years <= year]
    if len(candidates) > 0:
        return int(candidates.max())      # latest good year not after the slider
    return int(good_years.min())          # slider is before any data -> earliest good year


def key_findings(df: pd.DataFrame) -> list:
    """Headline numbers for the tiles at the top. Computed from the data at startup,
    so they stay correct if the dataset is updated. Returns (big text, small text) pairs."""
    # Largest emitter in the latest year, and largest *cumulative* (historical) emitter.
    y = latest_year(df, ["co2"], YEAR_MAX)
    this_year = df[df["year"] == y]
    top = this_year.nlargest(1, "co2").iloc[0]
    cum = this_year.nlargest(1, "cumulative_co2").iloc[0]

    return [
        (f"{top['country']}", f"largest emitter in {y} ({top['co2']:,.0f} Mt CO₂)"),
        (f"{cum['country']}", f"largest historical emitter ({cum['cumulative_co2'] / 1000:,.0f} Gt since 1750)"),
    ]


# ===========================================================================
# 3. CHART HELPERS (shared by several charts)
# ===========================================================================

def style(fig: go.Figure, title: str) -> go.Figure:
    """Apply the same look to every chart: white background, small fonts, light grid."""
    fig.update_layout(
        template="plotly_white",
        title=dict(text=title, x=0.01, font=dict(size=14, color=INK)),
        font=dict(family="Segoe UI, Helvetica, Arial, sans-serif", size=11, color=INK_2),
        margin=dict(l=55, r=15, t=40, b=40),
        legend=dict(title=None, font=dict(size=10)),
        # The figure is rebuilt after every click. A constant uirevision tells Plotly
        # "this is the same chart", so the user's zoom/pan is kept instead of reset.
        uirevision="keep",
        clickmode="event",   # clicks only send an event to Dash (we do the highlighting)
        hoverlabel=dict(font_size=11),
    )
    fig.update_xaxes(gridcolor=GRID, zeroline=False)
    fig.update_yaxes(gridcolor=GRID, zeroline=False)
    return fig


def log_ticks(lo: float, hi: float):
    """Colour-bar ticks for the log map. The map is coloured by log10(value), so the
    colour bar runs e.g. from -1 to 4. We put ticks at whole numbers and label them
    with the real values: -1 -> "0.1", 0 -> "1", 3 -> "1,000"."""
    exponents = list(range(int(np.floor(lo)), int(np.ceil(hi)) + 1))
    labels = [f"{10 ** e:,.0f}" if e >= 0 else f"{10 ** e:g}" for e in exponents]
    return exponents, labels


def highlight_scatter(fig: go.Figure, selected):
    """Fade every point except the selected country, which gets a black ring.

    px.scatter creates one "trace" (group of points) per continent. Each point carries
    its ISO3 code in customdata[0], so we can tell which point is the selected country.
    Plotly accepts a list here: one opacity/ring width per point.
    """
    for trace in fig.data:
        if trace.customdata is None:
            continue
        isos = [row[0] for row in trace.customdata]
        if selected:
            trace.marker.opacity = [1 if i == selected else DIMMED for i in isos]
            trace.marker.line.width = [3 if i == selected else 0.5 for i in isos]
            trace.marker.line.color = [INK if i == selected else "white" for i in isos]
        else:
            # No selection: all points equal. Slight transparency + thin white outline
            # keeps overlapping points distinguishable.
            trace.marker.opacity = 0.8
            trace.marker.line.width = 0.5
            trace.marker.line.color = "white"
    return fig


# ===========================================================================
# 4. THE APP
# ===========================================================================

def create_app() -> Dash:
    """Build the Dash app. Called once by app.py at startup."""
    df = load_data()
    names = df.drop_duplicates("iso3").set_index("iso3")["country"].to_dict()  # "AUT" -> "Austria"
    findings = key_findings(df)

    # assets_folder: Dash automatically serves and loads everything in it,
    # e.g. assets/style.css (the page layout) and the map outlines.
    app = Dash(__name__, assets_folder=resource_path("assets"), title="CO2 & Climate Vulnerability")

    def card(graph_id):
        """A white box containing one chart. The CSS class "card" defines the box look."""
        return html.Div(className="card", children=dcc.Graph(
            id=graph_id, config=GRAPH_CONFIG, style={"height": "100%"}))

    # -----------------------------------------------------------------------
    # LAYOUT: what is on the page. html.Div = a box; className links it to style.css.
    # Every element that a callback reads or writes needs an id.
    # -----------------------------------------------------------------------
    app.layout = html.Div(className="page", children=[
        # The invisible shared variable for the linked selection (None = nothing selected).
        dcc.Store(id="selected-country", data=None),

        # Header: title on the left, key-finding tiles on the right.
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

        # Controls row: year slider, map metric, continent filter, current selection.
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

        # The 2x2 grid of charts (grid layout is defined in style.css).
        html.Div(className="grid", children=[
            card("map"), card("wealth"), card("trend"), card("vulnerability"),
        ]),
    ])

    # -----------------------------------------------------------------------
    # CALLBACK: clicks -> selected country
    # Several Inputs: the function runs when ANY of them changes.
    # State = read the current value, but changing it does not trigger the callback.
    # -----------------------------------------------------------------------
    @app.callback(
        Output("selected-country", "data"),
        Input("map", "clickData"),
        Input("wealth", "clickData"),
        Input("vulnerability", "clickData"),
        Input("clear-selection", "n_clicks"),
        State("selected-country", "data"),
        prevent_initial_call=True,   # don't run when the page first loads
    )
    def select_country(map_click, wealth_click, vuln_click, _clear, current):
        # ctx.triggered_id tells us WHICH input caused this call (e.g. "map").
        trigger = ctx.triggered_id
        if trigger == "clear-selection":
            return None
        click = {"map": map_click, "wealth": wealth_click, "vulnerability": vuln_click}.get(trigger)
        if not click:
            return no_update          # no_update = leave the Output unchanged
        point = click["points"][0]
        # The map reports the country as "location"; the scatter plots carry it
        # in customdata[0] (we put the ISO3 code there when creating them).
        iso = point.get("location") or (point.get("customdata") or [None])[0]
        if not iso:
            return no_update
        # Clicking the already-selected country again deselects it.
        return None if iso == current else iso

    # CALLBACK: show the selected country's name and hide "Clear" when nothing is selected.
    @app.callback(Output("selection-label", "children"), Output("clear-selection", "style"),
                  Input("selected-country", "data"))
    def show_selection(iso):
        if not iso:
            return "No country selected", {"visibility": "hidden"}
        return html.Span(["Selected: ", html.B(names.get(iso, iso))]), {}

    # -----------------------------------------------------------------------
    # CHART 1: World map (choropleth) – the metric chosen in the dropdown
    # -----------------------------------------------------------------------
    @app.callback(Output("map", "figure"),
                  Input("year", "value"), Input("map-metric", "value"),
                  Input("continents", "value"), Input("selected-country", "data"))
    def update_map(year, metric, continents, selected):
        label, unit, scale, use_log = MAP_METRICS[metric]
        y = latest_year(df, [metric], year)
        d = df[(df["year"] == y) & df["continent"].isin(continents)].dropna(subset=[metric])

        # Log colour scale: colour by log10(value). log of 0 or negatives is undefined,
        # so those rows are dropped for log metrics.
        if use_log:
            d = d[d[metric] > 0]
        z = np.log10(d[metric]) if use_log else d[metric]

        colorbar = dict(title=dict(text=unit, font=dict(size=10)), thickness=10, len=0.8)
        zmin = zmax = zmid = None          # None = let Plotly choose the colour range
        if use_log:
            colorbar["tickvals"], colorbar["ticktext"] = log_ticks(z.min(), z.max())
        elif metric == "temp_change":
            # Diverging scale must be symmetric around 0, so that grey = "no change".
            # Use the 98th percentile of |value| as the limit, so one extreme country
            # doesn't wash out the colours of all others.
            zmax = float(np.nanpercentile(np.abs(d[metric]), 98))
            zmin, zmid = -zmax, 0

        # Thick black outline for the selected country, thin white borders for the rest.
        is_sel = (d["iso3"] == selected).tolist()
        fig = go.Figure(go.Choropleth(
            locations=d["iso3"],               # Plotly matches ISO3 codes to country shapes
            z=z, zmin=zmin, zmax=zmax, zmid=zmid,
            colorscale=scale, colorbar=colorbar,
            # customdata = extra values per country, used in the hover text.
            # We show the REAL value on hover, not the log10 value used for colouring.
            customdata=np.stack([d["country"], d[metric]], axis=-1),
            hovertemplate=f"<b>%{{customdata[0]}}</b><br>{label}: %{{customdata[1]:,.2f}} {unit}<extra></extra>",
            marker_line_width=[2.5 if s else 0.3 for s in is_sel],
            marker_line_color=[INK if s else "white" for s in is_sel],
        ))
        # "natural earth" projection: less distortion near the poles than the default.
        # Antarctica is cut off (lataxis_range) because it has no data and wastes space.
        fig.update_geos(showframe=False, showcoastlines=False, projection_type="natural earth",
                        showcountries=False, landcolor="#f2f2f2", showland=True, lataxis_range=[-58, 85])
        style(fig, f"{label}, {y}")
        fig.update_layout(margin=dict(l=0, r=0, t=40, b=0))
        return fig

    # -----------------------------------------------------------------------
    # CHART 2: Wealth vs. emissions (bubble chart)
    # x = GDP per capita, y = CO2 per capita, bubble size = population, colour = continent.
    # Both axes are log: values span several orders of magnitude, and on log axes
    # a straight line means "x% richer -> y% more emissions".
    # -----------------------------------------------------------------------
    @app.callback(Output("wealth", "figure"),
                  Input("year", "value"), Input("continents", "value"), Input("selected-country", "data"))
    def update_wealth(year, continents, selected):
        cols = ["gdp_per_capita", "co2_per_capita", "population"]
        y = latest_year(df, cols, year)    # GDP ends in 2022 -> falls back to 2022
        d = df[(df["year"] == y) & df["continent"].isin(continents)].dropna(subset=cols)
        d = d[d["co2_per_capita"] > 0]     # log axis cannot show 0
        fig = px.scatter(
            d, x="gdp_per_capita", y="co2_per_capita", size="population", size_max=40,
            color="continent", color_discrete_map=CONTINENT_COLORS,
            category_orders={"continent": CONTINENTS},   # same legend order everywhere
            log_x=True, log_y=True,
            custom_data=["iso3", "country", "population"],  # iso3 first: used for clicks
            labels={"gdp_per_capita": "GDP per capita (int. $, log)",
                    "co2_per_capita": "CO₂ per capita (t, log)"},
        )
        # Hover text. %{x}, %{y} = the point's values; %{customdata[i]} = our extra columns.
        # <extra></extra> hides the grey trace-name box Plotly adds by default.
        fig.update_traces(hovertemplate="<b>%{customdata[1]}</b><br>GDP per capita: $%{x:,.0f}"
                                        "<br>CO₂ per capita: %{y:.2f} t<br>Population: %{customdata[2]:,.0f}"
                                        "<extra></extra>")
        highlight_scatter(fig, selected)
        fig.update_xaxes(**GDP_TICKS)
        fig.update_yaxes(**CO2_PC_TICKS)
        return style(fig, f"Wealth vs. CO₂ per capita, {y} (bubble size = population)")

    # -----------------------------------------------------------------------
    # CHART 3: Trends over time (two stacked line charts sharing the x-axis)
    # Top: CO2 per capita, bottom: temperature change.
    # Two separate panels instead of ONE chart with two y-axes: dual-axis charts
    # suggest relationships that depend only on how the two scales were chosen.
    # -----------------------------------------------------------------------
    @app.callback(Output("trend", "figure"),
                  Input("year", "value"), Input("continents", "value"), Input("selected-country", "data"))
    def update_trend(year, continents, selected):
        d = df[df["year"].between(YEAR_MIN, YEAR_MAX)]
        fig = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.08,
                            subplot_titles=("CO₂ per capita (t)", "Warming since the mid-20th century (avg. 1951–1980), °C"))

        def add(series_by_year, name, color, width, dash=None):
            """Add one line to BOTH panels. `series_by_year` is a table indexed by year
            with the columns co2_per_capita and temp_change.
            legendgroup links the two lines, so clicking the legend hides both."""
            for row, col in ((1, "co2_per_capita"), (2, "temp_change")):
                s = series_by_year[col].dropna()
                fig.add_trace(go.Scatter(
                    x=s.index, y=s.values, name=name, legendgroup=name,
                    showlegend=(row == 1),             # one legend entry, not two
                    mode="lines", line=dict(color=color, width=width, dash=dash),
                    hovertemplate=f"{name}: %{{y:.2f}}<extra></extra>"), row=row, col=1)

        def median_by_year(rows):
            """Median across countries for every year. Median instead of mean, so a few
            extreme countries (e.g. Qatar's very high per-capita CO2) don't dominate."""
            return rows.groupby("year")[["co2_per_capita", "temp_change"]].median()

        if selected:
            # Selected country (black) compared with its continent and the world.
            c = d[d["iso3"] == selected].set_index("year")
            cont = c["continent"].iloc[0] if len(c) else None
            add(median_by_year(d), "World median", REFERENCE, 1.5, "dot")
            if cont:
                add(median_by_year(d[d["continent"] == cont]), f"{cont} median", CONTINENT_COLORS[cont], 1.5)
            add(c, names.get(selected, selected), INK, 2.5)
            title = f"{names.get(selected, selected)} over time"
        else:
            # No selection: one median line per (filtered) continent + the world median.
            for cont in [c for c in CONTINENTS if c in continents]:
                add(median_by_year(d[d["continent"] == cont]), cont, CONTINENT_COLORS[cont], 1.8)
            add(median_by_year(d), "World median", INK, 2.2, "dot")
            title = "Medians by continent over time (click a country for its own history)"

        fig.add_vline(x=year, line=dict(color=REFERENCE, width=1, dash="dash"))  # slider year
        fig.add_hline(y=0, line=dict(color=REFERENCE, width=1), row=2, col=1)    # 0 = baseline temperature
        style(fig, title)
        # "x unified": hovering shows all lines' values for that year in one box.
        fig.update_layout(hovermode="x unified", margin=dict(b=55),
                          legend=dict(orientation="h", yanchor="top", y=-0.1, x=0))
        fig.update_annotations(font=dict(size=11, color=INK_2), x=0, xanchor="left")  # panel titles
        return fig

    # -----------------------------------------------------------------------
    # CHART 4: Emissions vs. vulnerability (scatter plot)
    # x = CO2 per capita (log), y = ND-GAIN vulnerability (0–1, higher = worse).
    # Dashed median lines split the chart into four quadrants; the top-left one
    # ("low emissions, high vulnerability") is the key finding.
    # -----------------------------------------------------------------------
    @app.callback(Output("vulnerability", "figure"),
                  Input("year", "value"), Input("continents", "value"), Input("selected-country", "data"))
    def update_vulnerability(year, continents, selected):
        cols = ["co2_per_capita", "vulnerability"]
        y = latest_year(df, cols, year)
        all_y = df[df["year"] == y].dropna(subset=cols)
        all_y = all_y[all_y["co2_per_capita"] > 0]
        d = all_y[all_y["continent"].isin(continents)]   # only the plotted points are filtered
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

        # Medians are computed over ALL countries (all_y), not just the filtered ones,
        # so the quadrant lines stay put when continents are switched off.
        mx, my = all_y["co2_per_capita"].median(), all_y["vulnerability"].median()
        fig.add_vline(x=mx, line=dict(color=REFERENCE, width=1, dash="dash"))
        fig.add_hline(y=my, line=dict(color=REFERENCE, width=1, dash="dash"))
        # Quadrant labels. xref/yref="paper": position relative to the chart area
        # (0 = left/bottom, 1 = right/top) instead of data values.
        fig.add_annotation(text="low emissions,<br>high vulnerability", xref="paper", yref="paper",
                           x=0.01, y=0.99, xanchor="left", yanchor="top", showarrow=False,
                           font=dict(size=10, color=INK_2), align="left")
        fig.add_annotation(text="high emissions,<br>low vulnerability", xref="paper", yref="paper",
                           x=0.99, y=0.01, xanchor="right", yanchor="bottom", showarrow=False,
                           font=dict(size=10, color=INK_2), align="right")
        return style(fig, f"CO₂ per capita vs. climate vulnerability, {y} (dashed = medians)")

    return app