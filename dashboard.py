"""The dashboard itself: data loading, layout and callbacks.

PLACEHOLDER: this uses Gapminder data so the packaging can be tested now.
Replace load_data() and the charts once the merged CO2 dataset is ready.
"""
import os

import pandas as pd
import plotly.express as px
from dash import Dash, Input, Output, dcc, html

from paths import resource_path

# Map outlines are served from assets/topojson/ so the map also works offline.
# Without the file, Plotly falls back to downloading it from cdn.plot.ly.
_TOPOJSON_DIR = resource_path("assets", "topojson")
GRAPH_CONFIG = (
    {"topojsonURL": "/assets/topojson/"}
    if os.path.exists(os.path.join(_TOPOJSON_DIR, "world_110m.json"))
    else {}
)


def load_data() -> pd.DataFrame:
    return pd.read_csv(resource_path("data", "placeholder.csv"))


def create_app() -> Dash:
    df = load_data()
    years = sorted(df["year"].unique())

    app = Dash(__name__, assets_folder=resource_path("assets"), title="CO2 Dashboard")

    app.layout = html.Div(
        style={"fontFamily": "sans-serif", "padding": "8px 16px"},
        children=[
            html.H2("CO2 emissions and climate vulnerability (placeholder data)"),
            dcc.Slider(
                id="year",
                min=years[0],
                max=years[-1],
                step=None,
                value=years[-1],
                marks={int(y): str(y) for y in years},
            ),
            html.Div(
                style={"display": "grid", "gridTemplateColumns": "1fr 1fr", "gap": "8px"},
                children=[
                    dcc.Graph(id="map", config=GRAPH_CONFIG),
                    dcc.Graph(id="bubble", config=GRAPH_CONFIG),
                ],
            ),
        ],
    )

    @app.callback(Output("map", "figure"), Output("bubble", "figure"), Input("year", "value"))
    def update(year):
        d = df[df["year"] == year]
        fig_map = px.choropleth(
            d, locations="iso3", color="gdp_per_capita", hover_name="country",
            color_continuous_scale="Blues", title=f"GDP per capita, {year}",
        )
        fig_bubble = px.scatter(
            d, x="gdp_per_capita", y="life_exp", size="population", color="continent",
            hover_name="country", log_x=True, size_max=45, title="Wealth vs. life expectancy",
        )
        return fig_map, fig_bubble

    return app
