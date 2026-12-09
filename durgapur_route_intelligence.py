# ============================================================
# SMART ROUTE FINDER 6.0 — STREAMLIT EDITION
# Dijkstra + A* + AI traffic prediction + IoT simulation
# Academic prototype: simulated data, schematic road layout
# ============================================================

import random
from datetime import datetime
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import networkx as nx
import plotly.graph_objects as go
import streamlit as st
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score

st.set_page_config(
    page_title="Smart Route Finder 6.0",
    page_icon="🚦",
    layout="wide",
    initial_sidebar_state="expanded",
)

IST = ZoneInfo("Asia/Kolkata")
RNG_SEED = 42

NODES = {
    "Benachity": (0, 4),
    "City Center": (4, 5),
    "Sepco": (2, 3),
    "A-Zone": (1, 1),
    "Bidhannagar": (6, 3),
    "Muchipara": (8, 1),
    "DGP Station": (5, 0),
    "Fuljhore": (8, 5),
    "C-Zone": (3, 1),
    "Bhiringi": (-2, 3),
    "DSP Township": (-1, 0),
    "Durgapur Steel Plant": (0, -2),
    "Durgapur Barrage": (10, 7),
}

ROADS = [
    ("Benachity", "City Center", 5.2),
    ("Benachity", "Sepco", 3.1),
    ("Benachity", "Bhiringi", 2.8),
    ("Benachity", "A-Zone", 4.0),
    ("City Center", "Sepco", 3.5),
    ("City Center", "Bidhannagar", 4.2),
    ("City Center", "Fuljhore", 5.0),
    ("Sepco", "A-Zone", 2.5),
    ("Sepco", "C-Zone", 3.0),
    ("Sepco", "Bidhannagar", 5.0),
    ("A-Zone", "C-Zone", 2.0),
    ("A-Zone", "DSP Township", 3.8),
    ("C-Zone", "DGP Station", 4.1),
    ("C-Zone", "Muchipara", 6.0),
    ("Bidhannagar", "Fuljhore", 3.0),
    ("Bidhannagar", "Muchipara", 4.0),
    ("Bidhannagar", "DGP Station", 4.8),
    ("Muchipara", "DGP Station", 3.0),
    ("Muchipara", "Fuljhore", 5.0),
    ("Bhiringi", "DSP Township", 3.0),
    ("DSP Township", "Durgapur Steel Plant", 4.0),
    ("A-Zone", "Durgapur Steel Plant", 4.5),
    ("Fuljhore", "Durgapur Barrage", 6.0),
    ("City Center", "Durgapur Barrage", 8.0),
    ("DGP Station", "Durgapur Steel Plant", 5.5),
]

VEHICLES = {
    "Car": 35,
    "Bike": 40,
    "Bus": 25,
    "Emergency Vehicle": 50,
}

WEATHER_FACTORS = {
    "Clear": 0.10,
    "Cloudy": 0.30,
    "Rain": 0.65,
    "Heavy Rain": 0.90,
}


def now_ist():
    return datetime.now(IST).strftime("%d-%m-%Y %I:%M:%S %p IST")


@st.cache_resource
def train_prediction_model():
    rng = np.random.default_rng(RNG_SEED)
    n = 7000
    hours = rng.integers(0, 24, n)
    days = rng.integers(0, 7, n)
    vehicles = rng.integers(5, 251, n)
    weather = rng.uniform(0, 1, n)
    capacity = rng.integers(50, 121, n)
    incident = rng.integers(0, 2, n)
    peak = np.isin(hours, [8, 9, 10, 17, 18, 19, 20]).astype(int)

    congestion = (
        0.12 + vehicles / 350 + peak * 0.18
        + weather * 0.12 + incident * 0.25
        - capacity / 700 + rng.uniform(-0.04, 0.04, n)
    )
    y = np.clip(congestion, 0.05, 1.0)
    X = np.column_stack(
        [hours, days, vehicles, weather, capacity, incident, peak]
    )

    model = RandomForestRegressor(
        n_estimators=100,
        max_depth=12,
        random_state=RNG_SEED,
        n_jobs=-1,
    )
    model.fit(X, y)
    pred = model.predict(X)
    return model, mean_absolute_error(y, pred), r2_score(y, pred)


@st.cache_resource
def make_base_graph():
    graph = nx.Graph()
    for node, pos in NODES.items():
        graph.add_node(node, pos=pos)

    rng = random.Random(RNG_SEED)
    for u, v, distance in ROADS:
        graph.add_edge(
            u, v,
            distance=float(distance),
            speed=rng.randint(25, 45),
            capacity=rng.randint(60, 100),
            congestion=0.2,
            risk=round(rng.uniform(0.05, 0.35), 2),
            incident=False,
            sensor=rng.randint(20, 80),
            quality=0.9,
        )
    return graph


def refresh_network(weather, incident_probability=5):
    graph = st.session_state.network
    model, _, _ = train_prediction_model()
    now = datetime.now(IST)
    hour = now.hour
    day = now.weekday()
    weather_factor = WEATHER_FACTORS[weather]
    peak = int(hour in [8, 9, 10, 17, 18, 19, 20])

    seed = int(now.timestamp()) % (2**32 - 1)
    rng = np.random.default_rng(seed)

    for _, _, data in graph.edges(data=True):
        vehicles = int(rng.integers(10, 221))
        incident = bool(rng.random() < incident_probability / 100)
        prediction = model.predict([[
            hour, day, vehicles, weather_factor,
            data["capacity"], int(incident), peak
        ]])[0]
        data["congestion"] = float(np.clip(prediction, 0.05, 1.0))
        data["incident"] = incident
        data["sensor"] = vehicles
        data["speed"] = max(8, int(45 * (1 - data["congestion"] * 0.65)))
        data["quality"] = round(float(rng.uniform(0.65, 1.0)), 2)


def initialize_session():
    if "route_history" not in st.session_state:
        st.session_state.route_history = []
    if "network" not in st.session_state:
        st.session_state.network = make_base_graph().copy()
        refresh_network("Clear", 5)
    if "last_route" not in st.session_state:
        st.session_state.last_route = None


def sensor_dataframe():
    rows = []
    for u, v, data in st.session_state.network.edges(data=True):
        rows.append({
            "Road": f"{u} — {v}",
            "Vehicle Count": data["sensor"],
            "Congestion (%)": round(data["congestion"] * 100, 1),
            "Speed (km/h)": data["speed"],
            "Incident": "YES" if data["incident"] else "NO",
            "Data Quality (%)": round(data["quality"] * 100, 1),
        })
    return pd.DataFrame(rows)


def edge_cost(data, strategy, low_quality=False):
    distance = data["distance"]
    speed = max(data["speed"], 5)
    congestion = data["congestion"]
    risk = data["risk"]

    if low_quality:
        speed = 25
        congestion = 0.5

    if strategy == "Fastest":
        return distance / speed * 60
    if strategy == "Shortest":
        return distance
    if strategy == "Safest":
        return distance * (1 + risk * 3 + congestion * 0.4)
    return distance * (1 + congestion * 0.9 + risk * 0.6)


def build_active_graph(strategy, block_incidents, low_quality):
    source_graph = st.session_state.network
    graph = nx.Graph()
    graph.add_nodes_from(source_graph.nodes(data=True))

    for u, v, data in source_graph.edges(data=True):
        if block_incidents and data["incident"]:
            continue
        attrs = data.copy()
        attrs["weight"] = edge_cost(data, strategy, low_quality)
        graph.add_edge(u, v, **attrs)
    return graph


def find_route(source, destination, algorithm, strategy,
               block_incidents, low_quality):
    graph = build_active_graph(strategy, block_incidents, low_quality)

    if source == destination:
        return [source], graph

    if not nx.has_path(graph, source, destination):
        raise ValueError(
            "No available route. Disable incident blocking or choose another destination."
        )

    if algorithm == "Dijkstra":
        path = nx.dijkstra_path(graph, source, destination, weight="weight")
    else:
        positions = nx.get_node_attributes(st.session_state.network, "pos")
        ratios = []
        for u, v, data in graph.edges(data=True):
            x1, y1 = positions[u]
            x2, y2 = positions[v]
            geometric = np.hypot(x2 - x1, y2 - y1)
            if geometric > 0:
                ratios.append(data["weight"] / geometric)
        scale = min(ratios) if ratios else 0.0

        def heuristic(node, target):
            x1, y1 = positions[node]
            x2, y2 = positions[target]
            return scale * np.hypot(x2 - x1, y2 - y1)

        path = nx.astar_path(
            graph, source, destination,
            heuristic=heuristic, weight="weight"
        )
    return path, graph


def route_metrics(path, graph, vehicle):
    distance = travel_time = risk = congestion = 0.0
    count = 0

    for u, v in zip(path[:-1], path[1:]):
        data = graph[u][v]
        distance += data["distance"]
        speed = max(5, min(data["speed"], VEHICLES[vehicle]))
        travel_time += data["distance"] / speed * 60
        risk += data["risk"]
        congestion += data["congestion"]
        count += 1

    return {
        "distance": round(distance, 2),
        "time": round(travel_time, 1),
        "risk": round(risk / count * 100, 1) if count else 0,
        "congestion": round(congestion / count * 100, 1) if count else 0,
        "roads": count,
    }


def make_map(graph=None, path=None):
    if graph is None:
        graph = st.session_state.network
    path = path or []
    positions = nx.get_node_attributes(st.session_state.network, "pos")
    selected_edges = {
        frozenset((u, v)) for u, v in zip(path[:-1], path[1:])
    }

    fig = go.Figure()

    for u, v, data in graph.edges(data=True):
        x1, y1 = positions[u]
        x2, y2 = positions[v]
        selected = frozenset((u, v)) in selected_edges

        if selected:
            color = "#00E676"
        elif data["congestion"] > 0.7:
            color = "#FF5252"
        elif data["congestion"] > 0.4:
            color = "#FFB300"
        else:
            color = "#42A5F5"

        fig.add_trace(go.Scatter(
            x=[x1, x2, None],
            y=[y1, y2, None],
            mode="lines",
            line=dict(color=color, width=5 if selected else 2),
            hovertemplate=(
                f"{u} — {v}<br>Distance: {data['distance']} km"
                f"<br>Congestion: {data['congestion']*100:.1f}%"
                "<extra></extra>"
            ),
            showlegend=False,
        ))

    fig.add_trace(go.Scatter(
        x=[p[0] for p in positions.values()],
        y=[p[1] for p in positions.values()],
        mode="markers+text",
        text=list(positions.keys()),
        textposition="top center",
        marker=dict(size=14, color="white",
                    line=dict(color="#1565C0", width=2)),
        showlegend=False,
    ))

    if len(path) > 1:
        fig.add_trace(go.Scatter(
            x=[positions[n][0] for n in path],
            y=[positions[n][1] for n in path],
            mode="lines+markers",
            line=dict(color="#00E676", width=6),
            marker=dict(size=10, color="#00E676"),
            name="Selected route",
        ))

    fig.update_layout(
        title="DURGAPUR DIGITAL TWIN — SCHEMATIC ROAD NETWORK",
        template="plotly_dark",
        height=570,
        margin=dict(l=15, r=15, t=55, b=15),
        xaxis=dict(visible=False),
        yaxis=dict(visible=False, scaleanchor="x"),
        paper_bgcolor="#101827",
        plot_bgcolor="#101827",
        legend=dict(orientation="h"),
    )
    return fig


def analytics_figures():
    sensors = sensor_dataframe()

    congestion_fig = go.Figure(go.Bar(
        x=sensors["Road"], y=sensors["Congestion (%)"],
        marker_color="#42A5F5"
    ))
    congestion_fig.update_layout(
        title="ROAD-WISE TRAFFIC CONGESTION",
        template="plotly_dark", height=400, xaxis_tickangle=-45
    )

    sensor_fig = go.Figure(go.Bar(
        x=sensors["Road"], y=sensors["Vehicle Count"],
        marker_color="#26A69A"
    ))
    sensor_fig.update_layout(
        title="IOT VEHICLE SENSOR DATA",
        template="plotly_dark", height=400, xaxis_tickangle=-45
    )

    history = pd.DataFrame(st.session_state.route_history)
    journey_fig = go.Figure()
    if not history.empty:
        journey_fig.add_trace(go.Bar(
            x=history["Route"], y=history["Distance (km)"],
            name="Distance"
        ))
    journey_fig.update_layout(
        title="ROUTE DISTANCE HISTORY",
        template="plotly_dark", height=350
    )
    return congestion_fig, sensor_fig, journey_fig, history


# -------------------- INITIALIZE --------------------

model, MODEL_MAE, MODEL_R2 = train_prediction_model()
initialize_session()

# -------------------- STYLING --------------------

st.markdown("""
<style>
.main-header {
    padding: 1.3rem 1.5rem;
    border-radius: 16px;
    background: linear-gradient(110deg, #101827, #173B68);
    color: white;
    margin-bottom: 1rem;
}
.main-header h1 { color: white; margin-bottom: .25rem; }
.main-header p { color: #D5E7FF; margin: .15rem 0; }
div[data-testid="stMetric"] {
    background: rgba(80,120,160,.10);
    border: 1px solid rgba(120,160,200,.20);
    padding: 12px;
    border-radius: 12px;
}
</style>
""", unsafe_allow_html=True)

st.markdown("""
<div class="main-header">
<h1>🚦 SMART ROUTE FINDER 6.0</h1>
<p>Efficient Routing Techniques for Traffic Control Using IoT and Web Interface</p>
<p>DIJKSTRA • A* • AI TRAFFIC PREDICTION • DIGITAL TWIN</p>
<p>BCET | COMPUTER SCIENCE & ENGINEERING | 2025–2026</p>
</div>
""", unsafe_allow_html=True)

# -------------------- SIDEBAR --------------------

with st.sidebar:
    st.title("⚙️ Route Settings")
    source = st.selectbox("Source location", list(NODES.keys()), index=0)
    destination = st.selectbox("Destination location", list(NODES.keys()), index=1)
    algorithm = st.radio("Routing algorithm", ["A*", "Dijkstra"], index=0)
    strategy = st.selectbox(
        "Route strategy", ["Balanced", "Fastest", "Shortest", "Safest"]
    )
    vehicle = st.selectbox("Vehicle type", list(VEHICLES.keys()))
    weather = st.selectbox("Weather simulation", list(WEATHER_FACTORS.keys()))
    block_incidents = st.checkbox("Block roads with incidents", value=False)
    low_quality = st.checkbox("Low Quality Data Mode", value=False)

    st.divider()
    st.caption(f"🕒 {now_ist()}")
    st.caption("Traffic and sensor information are simulated.")

# -------------------- TABS --------------------

tab_route, tab_map, tab_analytics, tab_iot, tab_export = st.tabs([
    "🧭 Route Control",
    "🌐 Digital Twin Map",
    "📊 Analytics",
    "📡 IoT Monitoring",
    "📁 Export Reports",
])

with tab_route:
    st.subheader("Intelligent Route Planning")
    col_a, col_b = st.columns([1, 1])
    with col_a:
        st.write(f"**From:** {source}")
    with col_b:
        st.write(f"**To:** {destination}")

    calculate = st.button(
        "🚀 CALCULATE BEST ROUTE",
        type="primary",
        use_container_width=True,
        key="calculate_route"
    )

    if calculate:
        try:
            refresh_network(weather, 5)
            path, graph = find_route(
                source, destination, algorithm, strategy,
                block_incidents, low_quality
            )
            metrics = route_metrics(path, graph, vehicle)

            record = {
                "Time": now_ist(),
                "Route": f"{source} → {destination}",
                "Algorithm": algorithm,
                "Strategy": strategy,
                "Distance (km)": metrics["distance"],
                "Time (minutes)": metrics["time"],
                "Congestion (%)": metrics["congestion"],
                "Risk (%)": metrics["risk"],
            }
            st.session_state.route_history.append(record)
            st.session_state.last_route = {
                "path": path,
                "graph": graph,
                "metrics": metrics,
                "source": source,
                "destination": destination,
                "algorithm": algorithm,
                "strategy": strategy,
                "vehicle": vehicle,
            }
            st.success(f"Route calculated successfully at {now_ist()}")
        except Exception as exc:
            st.error(f"Route calculation failed: {exc}")

    last = st.session_state.last_route
    if last:
        m = last["metrics"]
        st.markdown("### Route Performance Report")
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Distance", f"{m['distance']} km")
        c2.metric("Estimated time", f"{m['time']} min")
        c3.metric("Congestion", f"{m['congestion']}%")
        c4.metric("Risk", f"{m['risk']}%")

        st.info(" → ".join(last["path"]))
        st.caption(
            f"Algorithm: {last['algorithm']} | Strategy: {last['strategy']} "
            f"| Vehicle: {last['vehicle']} | Roads: {m['roads']}"
        )
        st.plotly_chart(
            make_map(last["graph"], last["path"]),
            use_container_width=True,
            key="route_control_map"
        )

        st.markdown("### Compare route strategies")
        comparison_rows = []
        for method in ["Fastest", "Shortest", "Safest", "Balanced"]:
            try:
                p, g = find_route(
                    last["source"], last["destination"], "Dijkstra",
                    method, block_incidents, low_quality
                )
                mm = route_metrics(p, g, last["vehicle"])
                comparison_rows.append({
                    "Strategy": method,
                    "Distance (km)": mm["distance"],
                    "Time (minutes)": mm["time"],
                    "Congestion (%)": mm["congestion"],
                    "Risk (%)": mm["risk"],
                })
            except Exception:
                pass

        comparison_df = pd.DataFrame(comparison_rows)
        st.dataframe(comparison_df, use_container_width=True, hide_index=True)
        if not comparison_df.empty:
            comparison_chart = go.Figure(go.Bar(
                x=comparison_df["Strategy"],
                y=comparison_df["Time (minutes)"],
                marker_color="#42A5F5"
            ))
            comparison_chart.update_layout(
                title="Estimated travel time by strategy",
                template="plotly_dark", height=330
            )
            st.plotly_chart(
                comparison_chart,
                use_container_width=True,
                key="strategy_comparison_chart"
            )
    else:
        st.info("Choose route settings in the sidebar and click Calculate Best Route.")

with tab_map:
    st.subheader("Durgapur Digital Twin")
    st.caption("Schematic network representation; not a surveyed or live GPS map.")
    if st.session_state.last_route:
        last = st.session_state.last_route
        map_fig = make_map(last["graph"], last["path"])
    else:
        map_fig = make_map()

    st.plotly_chart(
        map_fig,
        use_container_width=True,
        key="digital_twin_map"
    )

    st.markdown(
        "🟢 Selected route · 🔵 Normal traffic · 🟠 Moderate congestion · 🔴 High congestion"
    )

with tab_analytics:
    st.subheader("Traffic Intelligence & Analytics")
    if st.button("🔄 Refresh analytics", key="refresh_analytics"):
        refresh_network(weather, 5)

    congestion_fig, sensor_fig, journey_fig, history_df = analytics_figures()
    col1, col2 = st.columns(2)
    with col1:
        st.plotly_chart(
            congestion_fig,
            use_container_width=True,
            key="analytics_congestion_chart"
        )
    with col2:
        st.plotly_chart(
            sensor_fig,
            use_container_width=True,
            key="analytics_sensor_chart"
        )
    st.plotly_chart(
        journey_fig,
        use_container_width=True,
        key="analytics_journey_chart"
    )

    st.markdown("### Route history")
    if history_df.empty:
        st.info("No routes calculated in this session yet.")
    else:
        st.dataframe(history_df, use_container_width=True, hide_index=True)

    st.markdown("### AI model diagnostics")
    a, b = st.columns(2)
    a.metric("Training MAE", f"{MODEL_MAE:.4f}")
    b.metric("Training R²", f"{MODEL_R2:.4f}")
    st.caption("These are training-set metrics on synthetic data, not real-world validation.")

with tab_iot:
    st.subheader("IoT Traffic Sensor Monitoring")
    if st.button("📡 Refresh IoT sensors", type="primary", key="refresh_iot"):
        refresh_network(weather, 5)
        st.success(f"Sensor simulation refreshed at {now_ist()}")

    sensors = sensor_dataframe()
    st.dataframe(sensors, use_container_width=True, hide_index=True)
    st.plotly_chart(
        make_map(),
        use_container_width=True,
        key="iot_monitoring_map"
    )

    incidents = sensors[sensors["Incident"] == "YES"]
    if incidents.empty:
        st.success("No simulated road incidents detected in this refresh.")
    else:
        st.warning(f"{len(incidents)} simulated incident(s) detected.")
        st.dataframe(incidents, use_container_width=True, hide_index=True)

with tab_export:
    st.subheader("Download Project Reports")
    st.write("Download the simulated IoT sensor readings, road network, and route history.")

    sensors = sensor_dataframe()
    roads_df = pd.DataFrame([
        {
            "From": u,
            "To": v,
            "Distance (km)": data["distance"],
            "Speed (km/h)": data["speed"],
            "Congestion": data["congestion"],
            "Risk": data["risk"],
            "Incident": data["incident"],
            "Data Quality": data["quality"],
        }
        for u, v, data in st.session_state.network.edges(data=True)
    ])
    history_df = pd.DataFrame(st.session_state.route_history)

    st.download_button(
        "⬇️ Download IoT Sensor CSV",
        sensors.to_csv(index=False).encode("utf-8"),
        file_name="IoT_Sensor_Report.csv",
        mime="text/csv",
        use_container_width=True,
        key="download_iot_csv"
    )
    st.download_button(
        "⬇️ Download Road Network CSV",
        roads_df.to_csv(index=False).encode("utf-8"),
        file_name="Road_Network_Report.csv",
        mime="text/csv",
        use_container_width=True,
        key="download_roads_csv"
    )
    st.download_button(
        "⬇️ Download Route History CSV",
        history_df.to_csv(index=False).encode("utf-8"),
        file_name="Route_History.csv",
        mime="text/csv",
        use_container_width=True,
        key="download_history_csv"
    )

st.divider()
st.caption(
    "SMART ROUTE FINDER 6.0 | BCET CSE Project | "
    "Traffic, incidents, sensor readings and AI training data are simulated. "
    "The map is schematic and does not provide live GPS navigation."
)
