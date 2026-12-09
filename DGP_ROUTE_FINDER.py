# ============================================================
# SMART ROUTE FINDER 6.0 (65 DURGAPUR HUBS) | STREAMLIT APP
# Dijkstra + A* + Multi-Stop TSP + AI + IoT + Digital Twin
# ============================================================


import os
import random
import tempfile
import zipfile
import warnings
from itertools import permutations
from datetime import datetime
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import networkx as nx
import plotly.graph_objects as go
import streamlit as st

from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split

warnings.filterwarnings("ignore")
random.seed(42)
np.random.seed(42)

IST = ZoneInfo("Asia/Kolkata")

st.set_page_config(
    page_title="Smart Route Finder 6.0",
    page_icon="🧭",
    layout="wide",
)

# ============================================================
# 1. 85 DURGAPUR HUBS & ARTERIAL ROAD NETWORK
# ============================================================

NODES = {
  # --- Central & Commercial Core (10) ---
    "City Center": {"lat": 23.5450, "lon": 87.3450, "pos": (4.2, 4.8)},
    "Junction Mall": {"lat": 23.5435, "lon": 87.3495, "pos": (4.7, 4.6)},
    "Ambuja": {"lat": 23.5410, "lon": 87.3540, "pos": (5.2, 4.5)},
    "Recol Park": {"lat": 23.5465, "lon": 87.3510, "pos": (4.9, 5.1)},
    "Gandhi More": {"lat": 23.5480, "lon": 87.3420, "pos": (3.9, 5.3)},
    "Purbachal": {"lat": 23.5505, "lon": 87.3485, "pos": (4.5, 5.7)},
    "Uday Nagar": {"lat": 23.5390, "lon": 87.3440, "pos": (4.1, 3.9)},
    "Subhash Pally": {"lat": 23.5425, "lon": 87.3390, "pos": (3.6, 4.4)},
    "Mahatma Gandhi More": {"lat": 23.5460, "lon": 87.3350, "pos": (3.2, 5.0)},
    "Clock Tower": {"lat": 23.5442, "lon": 87.3472, "pos": (4.45, 4.72)},

    # --- Bidhannagar, Fuljhore & North-East (16) ---
    "Sec-1 Bidhannagar": {"lat": 23.5515, "lon": 87.3580, "pos": (5.8, 5.5)},
    "Bidhannagar": {"lat": 23.5490, "lon": 87.3660, "pos": (6.5, 4.8)},
    "Sec-2 Bidhannagar": {"lat": 23.5465, "lon": 87.3740, "pos": (7.1, 4.2)},
    "Sec-2B Bidhannagar": {"lat": 23.5430, "lon": 87.3790, "pos": (7.6, 3.7)},
    "Sec-3 Bidhannagar": {"lat": 23.5535, "lon": 87.3650, "pos": (6.4, 5.9)},
    "Prantika": {"lat": 23.5575, "lon": 87.3720, "pos": (7.4, 6.6)},
    "Fuljhore": {"lat": 23.5530, "lon": 87.3820, "pos": (8.2, 5.6)},
    "Fuljhore More": {"lat": 23.5555, "lon": 87.3880, "pos": (8.8, 6.1)},
    "IQ City": {"lat": 23.5620, "lon": 87.3890, "pos": (9.0, 7.2)},
    "Sovapur": {"lat": 23.5680, "lon": 87.3940, "pos": (9.6, 8.2)},
    "Malandighi": {"lat": 23.5780, "lon": 87.4050, "pos": (10.8, 9.5)},
    "Arrah Kalinagar": {"lat": 23.5610, "lon": 87.3620, "pos": (6.2, 7.2)},
    "Shibpur": {"lat": 23.5710, "lon": 87.3750, "pos": (7.6, 8.6)},
    "Jemua": {"lat": 23.5660, "lon": 87.3830, "pos": (8.4, 7.8)},
    "Kharibari": {"lat": 23.5740, "lon": 87.3910, "pos": (9.2, 8.9)},
    "BCET Campus": {"lat": 23.5510, "lon": 87.3775, "pos": (7.7, 5.2)},

    # --- Muchipara, DPL & East NH-19 Corridor (13) ---
    "Muchipara": {"lat": 23.5350, "lon": 87.3760, "pos": (7.8, 2.2)},
    "Bidhan Pally": {"lat": 23.5385, "lon": 87.3710, "pos": (7.2, 2.8)},
    "DPL Township": {"lat": 23.5320, "lon": 87.3920, "pos": (9.4, 3.6)},
    "DTPS": {"lat": 23.5410, "lon": 87.4020, "pos": (10.2, 5.2)},
    "Bamunara": {"lat": 23.5280, "lon": 87.4010, "pos": (10.3, 2.7)},
    "Banskopa": {"lat": 23.5210, "lon": 87.4120, "pos": (11.2, 2.0)},
    "Gopalpur": {"lat": 23.5270, "lon": 87.4280, "pos": (12.2, 3.2)},
    "Rajbandh": {"lat": 23.5160, "lon": 87.4380, "pos": (13.0, 1.4)},
    "Kanksa More": {"lat": 23.5140, "lon": 87.4620, "pos": (14.6, 0.8)},
    "Panagarh Bazar": {"lat": 23.4550, "lon": 87.4680, "pos": (15.5, -2.5)},
    "Panagarh More": {"lat": 23.4680, "lon": 87.4620, "pos": (15.1, -1.7)},
    "Budbud Link": {"lat": 23.4380, "lon": 87.5350, "pos": (17.5, -4.2)},
    "DPL Colony Gate": {"lat": 23.5345, "lon": 87.3860, "pos": (8.8, 3.3)},

    # --- Station, Sagarbhanga & South Corridor (11) ---
    "Sagarbhanga": {"lat": 23.5290, "lon": 87.3510, "pos": (4.8, 2.2)},
    "Shastri Nagar": {"lat": 23.5235, "lon": 87.3500, "pos": (4.7, 0.8)},
    "DGP Station": {"lat": 23.5190, "lon": 87.3580, "pos": (5.4, -0.5)},
    "Station Bazar": {"lat": 23.5165, "lon": 87.3540, "pos": (5.0, -1.1)},
    "Gopalmath": {"lat": 23.5110, "lon": 87.3690, "pos": (6.6, -1.6)},
    "Angadpur": {"lat": 23.5040, "lon": 87.3520, "pos": (4.9, -2.3)},
    "Durgapur Barrage": {"lat": 23.4770, "lon": 87.3036, "pos": (4.8, -3.8)},
    "Barjora Link": {"lat": 23.4620, "lon": 87.2950, "pos": (4.0, -5.0)},
    "Tilak Road": {"lat": 23.5260, "lon": 87.3550, "pos": (5.1, 1.5)},
    "Station Feeder More": {"lat": 23.5215, "lon": 87.3530, "pos": (4.95, 0.2)},
    "Damodar Ghat": {"lat": 23.4850, "lon": 87.3120, "pos": (5.2, -3.2)},

    # --- Steel Township (Zones, Sepco, Benachity) (16) ---
    "Sepco": {"lat": 23.5380, "lon": 87.3260, "pos": (2.2, 3.6)},
    "C-Zone": {"lat": 23.5250, "lon": 87.3340, "pos": (3.2, 1.4)},
    "C-Zone Market": {"lat": 23.5280, "lon": 87.3300, "pos": (2.8, 2.0)},
    "Edison Road": {"lat": 23.5320, "lon": 87.3210, "pos": (1.8, 2.5)},
    "A-Zone": {"lat": 23.5240, "lon": 87.3120, "pos": (1.0, 1.5)},
    "Chandidas Market": {"lat": 23.5265, "lon": 87.3150, "pos": (1.3, 1.9)},
    "B-Zone": {"lat": 23.5320, "lon": 87.3020, "pos": (-0.2, 2.8)},
    "Anand Vihar": {"lat": 23.5355, "lon": 87.3080, "pos": (0.4, 3.3)},
    "Bhattacharjee More": {"lat": 23.5430, "lon": 87.3140, "pos": (0.3, 3.9)},
    "Benachity": {"lat": 23.5485, "lon": 87.3190, "pos": (0.8, 4.8)},
    "54 Feet Road": {"lat": 23.5515, "lon": 87.3250, "pos": (1.4, 5.4)},
    "Kaliganj": {"lat": 23.5550, "lon": 87.3330, "pos": (2.4, 6.0)},
    "Srinagar Pally": {"lat": 23.5535, "lon": 87.3120, "pos": (0.2, 5.8)},
    "A-Zone Main Market": {"lat": 23.5220, "lon": 87.3180, "pos": (1.5, 1.1)},
    "B-Zone More": {"lat": 23.5340, "lon": 87.2980, "pos": (-0.5, 3.1)},
    "Benachity Bazar": {"lat": 23.5495, "lon": 87.3215, "pos": (1.05, 5.0)},

    # --- North-West, NIT & Waria (9) ---
    "Mamra": {"lat": 23.5560, "lon": 87.3020, "pos": (1.4, 6.8)},
    "Mamra Bazar": {"lat": 23.5585, "lon": 87.3060, "pos": (1.8, 7.2)},
    "Waria": {"lat": 23.5620, "lon": 87.3160, "pos": (2.6, 7.8)},
    "Waria Station": {"lat": 23.5665, "lon": 87.3120, "pos": (2.2, 8.5)},
    "NIT Durgapur": {"lat": 23.5480, "lon": 87.2910, "pos": (-0.6, 5.6)},
    "CMERI Colony": {"lat": 23.5445, "lon": 87.2950, "pos": (-0.3, 4.9)},
    "Dhandabag": {"lat": 23.5540, "lon": 87.2850, "pos": (-1.4, 6.5)},
    "Recol Colony": {"lat": 23.5515, "lon": 87.2965, "pos": (-0.1, 6.1)},
    "Ukhra Link": {"lat": 23.5680, "lon": 87.2780, "pos": (-2.2, 8.2)},

    # --- Industrial Belt & West NH-19 Corridor (9) ---
    "Bhiringi": {"lat": 23.5365, "lon": 87.2870, "pos": (-1.8, 3.8)},
    "Bhiringi More": {"lat": 23.5395, "lon": 87.2895, "pos": (-1.5, 4.3)},
    "DSP Township": {"lat": 23.5160, "lon": 87.2840, "pos": (-1.6, 0.8)},
    "Alloy Steels Plant": {"lat": 23.5120, "lon": 87.2980, "pos": (0.0, -0.4)},
    "Durgapur Steel Plant": {"lat": 23.5030, "lon": 87.2720, "pos": (-1.8, -2.0)},
    "Coke Oven": {"lat": 23.5090, "lon": 87.2650, "pos": (-2.6, -1.1)},
    "Oyaria": {"lat": 23.5490, "lon": 87.2680, "pos": (-3.0, 5.2)},
    "Andal Airport": {"lat": 23.5615, "lon": 87.2420, "pos": (-4.5, 6.2)},
    "Andal More": {"lat": 23.5550, "lon": 87.2550, "pos": (-3.7, 5.7)},
}

ROADS = [
  # Central Core (15)
    ("City Center", "Junction Mall", 0.8),
    ("City Center", "Ambuja", 1.5),
    ("City Center", "Recol Park", 0.9),
    ("City Center", "Gandhi More", 1.1),
    ("City Center", "Uday Nagar", 1.0),
    ("City Center", "Subhash Pally", 0.9),
    ("City Center", "Clock Tower", 0.4),
    ("City Center", "Sepco", 2.7),
    ("Junction Mall", "Ambuja", 0.9),
    ("Junction Mall", "Uday Nagar", 1.1),
    ("Junction Mall", "Clock Tower", 0.5),
    ("Recol Park", "Purbachal", 1.0),
    ("Recol Park", "Sec-1 Bidhannagar", 1.2),
    ("Gandhi More", "Purbachal", 1.1),
    ("Gandhi More", "Mahatma Gandhi More", 1.0),
    ("Gandhi More", "Kaliganj", 1.6),
    ("Gandhi More", "54 Feet Road", 1.9),
    ("Subhash Pally", "Mahatma Gandhi More", 0.8),
    ("Subhash Pally", "Uday Nagar", 0.9),
    ("Uday Nagar", "Sagarbhanga", 1.7),

    # Bidhannagar & North-East (24)
    ("Sec-1 Bidhannagar", "Bidhannagar", 1.1),
    ("Sec-1 Bidhannagar", "Sec-3 Bidhannagar", 0.9),
    ("Sec-1 Bidhannagar", "Prantika", 1.9),
    ("Sec-1 Bidhannagar", "Arrah Kalinagar", 1.8),
    ("Sec-3 Bidhannagar", "Bidhannagar", 0.8),
    ("Sec-3 Bidhannagar", "Prantika", 1.1),
    ("Sec-3 Bidhannagar", "Arrah Kalinagar", 1.4),
    ("Ambuja", "Bidhannagar", 1.8),
    ("Ambuja", "Sagarbhanga", 1.6),
    ("Bidhannagar", "Sec-2 Bidhannagar", 1.8),
    ("Bidhannagar", "Prantika", 1.6),
    ("Bidhannagar", "Fuljhore", 2.1),
    ("Bidhannagar", "BCET Campus", 1.3),
    ("Bidhannagar", "Bidhan Pally", 1.7),
    ("Sec-2 Bidhannagar", "Sec-2B Bidhannagar", 1.1),
    ("Sec-2 Bidhannagar", "Muchipara", 2.1),
    ("Sec-2B Bidhannagar", "Muchipara", 1.5),
    ("Sec-2B Bidhannagar", "DPL Colony Gate", 1.6),
    ("Prantika", "Fuljhore", 1.4),
    ("Prantika", "Arrah Kalinagar", 1.7),
    ("Fuljhore", "BCET Campus", 0.7),
    ("Fuljhore", "Fuljhore More", 0.9),
    ("Fuljhore", "DPL Township", 2.6),
    ("Fuljhore More", "DTPS", 2.1),
    ("Fuljhore More", "IQ City", 1.4),
    ("Fuljhore More", "Jemua", 1.6),
    ("IQ City", "Sovapur", 1.5),
    ("IQ City", "Jemua", 1.1),
    ("Sovapur", "Malandighi", 2.4),
    ("Sovapur", "Kharibari", 1.4),
    ("Arrah Kalinagar", "Shibpur", 2.1),
    ("Shibpur", "Sovapur", 2.6),
    ("Shibpur", "Jemua", 1.2),
    ("Jemua", "Kharibari", 1.5),
    ("Kharibari", "Malandighi", 1.8),

    # Muchipara, DPL & East NH-19 (17)
    ("Bidhan Pally", "Muchipara", 1.2),
    ("Bidhan Pally", "DPL Colony Gate", 1.9),
    ("DPL Colony Gate", "Muchipara", 1.4),
    ("DPL Colony Gate", "DPL Township", 1.1),
    ("Muchipara", "DPL Township", 2.5),
    ("Muchipara", "Bamunara", 2.8),
    ("Muchipara", "DGP Station", 2.9),
    ("Muchipara", "Gopalmath", 3.1),
    ("DPL Township", "DTPS", 1.8),
    ("DPL Township", "Bamunara", 1.4),
    ("DTPS", "Gopalpur", 3.2),
    ("Bamunara", "Banskopa", 1.9),
    ("Banskopa", "Gopalpur", 2.2),
    ("Banskopa", "Rajbandh", 3.1),
    ("Gopalpur", "Rajbandh", 2.4),
    ("Rajbandh", "Kanksa More", 2.8),
    ("Kanksa More", "Panagarh More", 6.2),
    ("Panagarh More", "Panagarh Bazar", 1.6),
    ("Panagarh More", "Budbud Link", 8.5),

    # Station, Sagarbhanga & South (14)
    ("Sagarbhanga", "Tilak Road", 0.8),
    ("Sagarbhanga", "Shastri Nagar", 1.7),
    ("Sagarbhanga", "C-Zone Market", 2.1),
    ("Tilak Road", "Station Feeder More", 1.4),
    ("Shastri Nagar", "Station Feeder More", 0.7),
    ("Shastri Nagar", "DGP Station", 1.3),
    ("Station Feeder More", "DGP Station", 0.9),
    ("DGP Station", "Station Bazar", 0.8),
    ("DGP Station", "C-Zone", 3.4),
    ("Station Bazar", "Gopalmath", 2.1),
    ("Station Bazar", "Angadpur", 1.9),
    ("Angadpur", "Damodar Ghat", 3.6),
    ("Damodar Ghat", "Durgapur Barrage", 1.8),
    ("Durgapur Barrage", "Barjora Link", 2.6),

    # Steel Township & Benachity (23)
    ("Mahatma Gandhi More", "Sepco", 1.4),
    ("Mahatma Gandhi More", "Benachity", 2.2),
    ("Sepco", "C-Zone Market", 1.6),
    ("Sepco", "Edison Road", 1.4),
    ("Sepco", "Bhattacharjee More", 1.6),
    ("Sepco", "54 Feet Road", 1.8),
    ("C-Zone Market", "C-Zone", 1.0),
    ("C-Zone", "A-Zone Main Market", 2.1),
    ("C-Zone", "A-Zone", 2.8),
    ("Edison Road", "Chandidas Market", 1.2),
    ("Edison Road", "Anand Vihar", 1.5),
    ("A-Zone", "Chandidas Market", 0.9),
    ("A-Zone", "A-Zone Main Market", 0.8),
    ("A-Zone Main Market", "Alloy Steels Plant", 1.7),
    ("A-Zone", "B-Zone", 2.2),
    ("A-Zone", "Alloy Steels Plant", 2.1),
    ("Chandidas Market", "Bhattacharjee More", 2.2),
    ("B-Zone", "Anand Vihar", 1.1),
    ("B-Zone", "B-Zone More", 0.7),
    ("B-Zone", "Bhiringi", 2.0),
    ("B-Zone", "DSP Township", 2.6),
    ("Anand Vihar", "Bhattacharjee More", 1.3),
    ("Bhattacharjee More", "Benachity", 1.2),
    ("Benachity", "Benachity Bazar", 0.4),
    ("Benachity", "54 Feet Road", 1.1),
    ("Benachity", "Srinagar Pally", 1.2),
    ("Benachity", "CMERI Colony", 2.6),
    ("Benachity Bazar", "54 Feet Road", 0.8),
    ("54 Feet Road", "Kaliganj", 1.3),
    ("Kaliganj", "Waria", 2.3),
    ("Srinagar Pally", "Mamra", 1.4),

    # North-West, NIT & Waria (13)
    ("Mamra", "Mamra Bazar", 0.8),
    ("Mamra", "Recol Colony", 1.2),
    ("Mamra", "NIT Durgapur", 2.2),
    ("Mamra", "Dhandabag", 1.9),
    ("Mamra Bazar", "Waria", 1.5),
    ("Waria", "Waria Station", 1.1),
    ("Recol Colony", "NIT Durgapur", 1.0),
    ("NIT Durgapur", "CMERI Colony", 0.9),
    ("NIT Durgapur", "Dhandabag", 1.3),
    ("NIT Durgapur", "Bhiringi More", 1.5),
    ("CMERI Colony", "Bhiringi More", 1.2),
    ("Dhandabag", "Oyaria", 2.2),
    ("Dhandabag", "Ukhra Link", 2.5),
    ("Ukhra Link", "Andal More", 3.4),

    # Industrial Belt & West NH-19 (12)
    ("B-Zone More", "Bhiringi", 1.4),
    ("B-Zone More", "Bhiringi More", 1.5),
    ("Bhiringi More", "Bhiringi", 0.8),
    ("Bhiringi More", "Oyaria", 2.4),
    ("Bhiringi", "DSP Township", 2.9),
    ("DSP Township", "Alloy Steels Plant", 2.4),
    ("DSP Township", "Durgapur Steel Plant", 2.2),
    ("DSP Township", "Coke Oven", 2.3),
    ("Alloy Steels Plant", "Durgapur Steel Plant", 3.0),
    ("Durgapur Steel Plant", "Coke Oven", 1.5),
    ("Oyaria", "Andal More", 1.8),
    ("Andal More", "Andal Airport", 2.1),
]

ROAD_CHOICES = [f"{u} — {v}" for u, v, _ in ROADS]

VEHICLES = {
    "Car": 35,
    "Bike": 40,
    "Bus": 25,
    "Emergency Vehicle": 50,
}


def now_ist():
    return datetime.now(IST).strftime("%d-%m-%Y %I:%M:%S %p IST")


@st.cache_resource
def train_traffic_model():
    rng = random.Random(42)
    np_rng = np.random.default_rng(42)
    X_data, y_data = [], []

    for _ in range(7000):
        hour = rng.randint(0, 23)
        day = rng.randint(0, 6)
        vehicles = rng.randint(5, 250)
        weather = rng.uniform(0, 1)
        capacity = rng.randint(50, 120)
        incident = rng.randint(0, 1)
        peak = int(hour in [8, 9, 10, 17, 18, 19, 20])

        congestion = (
            0.12
            + vehicles / 350
            + peak * 0.18
            + weather * 0.12
            + incident * 0.25
            - capacity / 700
            + float(np_rng.uniform(-0.04, 0.04))
        )
        X_data.append([hour, day, vehicles, weather, capacity, incident, peak])
        y_data.append(float(np.clip(congestion, 0.05, 1.0)))

    X_train, X_test, y_train, y_test = train_test_split(
        X_data, y_data, test_size=0.2, random_state=42
    )
    reg = RandomForestRegressor(
        n_estimators=100, max_depth=12, random_state=42, n_jobs=-1
    )
    reg.fit(X_train, y_train)
    preds = reg.predict(X_test)
    return reg, float(mean_absolute_error(y_test, preds)), float(r2_score(y_test, preds))


MODEL, MODEL_MAE, MODEL_R2 = train_traffic_model()


def build_base_graph():
    rng = random.Random(42)
    graph = nx.Graph()
    for node, info in NODES.items():
        graph.add_node(node, pos=info["pos"], lat=info["lat"], lon=info["lon"])
    for u, v, distance in ROADS:
        graph.add_edge(
            u,
            v,
            distance=distance,
            speed=rng.randint(25, 45),
            capacity=rng.randint(60, 100),
            congestion=0.2,
            risk=round(rng.uniform(0.05, 0.35), 2),
            incident=False,
            manual_closure=False,
            sensor=rng.randint(20, 80),
            quality=0.9,
        )
    return graph


if "graph" not in st.session_state:
    st.session_state.graph = build_base_graph()
if "route_history" not in st.session_state:
    st.session_state.route_history = []
if "active_path" not in st.session_state:
    st.session_state.active_path = []
if "last_report" not in st.session_state:
    st.session_state.last_report = ""
if "last_comparison_df" not in st.session_state:
    st.session_state.last_comparison_df = pd.DataFrame()
if "last_updated" not in st.session_state:
    st.session_state.last_updated = ""


def update_network(weather="Clear", incident_probability=5, hour_override="Live Clock"):
    G = st.session_state.graph
    hour = datetime.now(IST).hour if hour_override == "Live Clock" else int(hour_override)
    day = datetime.now(IST).weekday()
    weather_factor = {"Clear": 0.10, "Cloudy": 0.30, "Rain": 0.65, "Heavy Rain": 0.90}.get(
        weather, 0.10
    )
    peak = int(hour in [8, 9, 10, 17, 18, 19, 20])

    for u, v, data in G.edges(data=True):
        vehicles = random.randint(10, 220)
        incident = random.random() < incident_probability / 100
        pred = MODEL.predict(
            [[hour, day, vehicles, weather_factor, data["capacity"], int(incident), peak]]
        )[0]
        data["congestion"] = float(np.clip(pred, 0.05, 1.0))
        data["incident"] = incident
        data["sensor"] = vehicles
        data["speed"] = max(8, int(45 * (1 - data["congestion"] * 0.65)))
        data["quality"] = round(random.uniform(0.65, 1.0), 2)


def apply_manual_closures(closed_roads):
    G = st.session_state.graph
    closed_set = set(closed_roads or [])
    for u, v, data in G.edges(data=True):
        data["manual_closure"] = (f"{u} — {v}" in closed_set) or (f"{v} — {u}" in closed_set)


def sensor_dataframe():
    G = st.session_state.graph
    rows = []
    for u, v, data in G.edges(data=True):
        status = (
            "CLOSED"
            if data.get("manual_closure")
            else ("INCIDENT" if data["incident"] else "OPEN")
        )
        rows.append(
            {
                "Road": f"{u} — {v}",
                "Distance (km)": data["distance"],
                "Vehicle Count": data["sensor"],
                "Congestion (%)": round(data["congestion"] * 100, 1),
                "Speed (km/h)": data["speed"],
                "Status": status,
                "Data Quality (%)": round(data["quality"] * 100, 1),
            }
        )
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


def active_graph(strategy, block_incidents, low_quality):
    G = st.session_state.graph
    H = nx.Graph()
    H.add_nodes_from(G.nodes(data=True))
    for u, v, data in G.edges(data=True):
        if data.get("manual_closure"):
            continue
        if block_incidents and data["incident"]:
            continue
        new_data = data.copy()
        new_data["weight"] = edge_cost(data, strategy, low_quality)
        H.add_edge(u, v, **new_data)
    return H


def find_route(source, destination, algorithm, strategy, block_incidents, low_quality, H=None):
    G = st.session_state.graph
    if H is None:
        H = active_graph(strategy, block_incidents, low_quality)
    if source == destination:
        return [source], H
    if not nx.has_path(H, source, destination):
        raise ValueError("No available route. Try disabling incident blocking or clearing closed roads.")
    if algorithm == "Dijkstra":
        path = nx.dijkstra_path(H, source, destination, weight="weight")
    else:
        positions = nx.get_node_attributes(G, "pos")
        ratios = []
        for u, v, data in H.edges(data=True):
            x1, y1 = positions[u]
            x2, y2 = positions[v]
            geom = np.hypot(x2 - x1, y2 - y1)
            if geom > 0:
                ratios.append(data["weight"] / geom)
        scale = min(ratios) if ratios else 0.0

        def heuristic(node, target):
            x1, y1 = positions[node]
            x2, y2 = positions[target]
            return scale * np.hypot(x2 - x1, y2 - y1)

        path = nx.astar_path(H, source, destination, heuristic=heuristic, weight="weight")
    return path, H


def optimize_multi_stop(stops, algorithm, strategy, vehicle, block_incidents, low_quality):
    cleaned = []
    for s in (stops or []):
        if s and s in NODES and s not in cleaned:
            cleaned.append(s)
    if len(cleaned) < 2:
        raise ValueError("Select at least 2 distinct Durgapur locations.")

    H = active_graph(strategy, block_incidents, low_quality)
    start = cleaned[0]
    middle = cleaned[1:]
    best_order = None
    best_time = float("inf")
    best_path = []

    for perm in permutations(middle):
        order = [start] + list(perm)
        total_time = 0.0
        full_path = []
        valid = True
        for a, b in zip(order[:-1], order[1:]):
            try:
                seg_path, _ = find_route(
                    a, b, algorithm, strategy, block_incidents, low_quality, H=H
                )
                seg_metrics = route_metrics(seg_path, H, vehicle)
                total_time += seg_metrics["time"]
                full_path.extend(seg_path if not full_path else seg_path[1:])
            except ValueError:
                valid = False
                break
        if valid and total_time < best_time:
            best_time = total_time
            best_order = order
            best_path = full_path

    if not best_order:
        raise ValueError("No valid path connects all selected stops under current road closures.")
    return best_order, best_path, H


def route_metrics(path, H, vehicle):
    distance = travel_time = risk = congestion = 0.0
    count = 0
    for u, v in zip(path[:-1], path[1:]):
        data = H[u][v]
        distance += data["distance"]
        speed = max(5, min(data["speed"], VEHICLES[vehicle]))
        travel_time += data["distance"] / speed * 60
        risk += data["risk"]
        congestion += data["congestion"]
        count += 1
    return {
        "distance": round(distance, 2),
        "time": round(travel_time, 1),
        "risk": round(risk / count * 100, 1) if count else 0.0,
        "congestion": round(congestion / count * 100, 1) if count else 0.0,
        "roads": count,
    }


def draw_schematic_map(H, path):
    G = st.session_state.graph
    path = path or []
    positions = nx.get_node_attributes(G, "pos")
    selected_edges = {frozenset((u, v)) for u, v in zip(path[:-1], path[1:])}
    fig = go.Figure()

    for u, v, data in H.edges(data=True):
        x1, y1 = positions[u]
        x2, y2 = positions[v]
        selected = frozenset((u, v)) in selected_edges
        color = (
            "#00E676"
            if selected
            else ("#FF5252" if data["congestion"] > 0.7 else ("#FFB300" if data["congestion"] > 0.4 else "#42A5F5"))
        )
        fig.add_trace(
            go.Scatter(
                x=[x1, x2, None],
                y=[y1, y2, None],
                mode="lines",
                line=dict(color=color, width=5 if selected else 2),
                hovertemplate=(
                    f"{u} — {v}<br>Distance: {data['distance']} km<br>"
                    f"Speed: {data['speed']} km/h<br>Congestion: {data['congestion']*100:.1f}%<extra></extra>"
                ),
                showlegend=False,
            )
        )

    fig.add_trace(
        go.Scatter(
            x=[p[0] for p in positions.values()],
            y=[p[1] for p in positions.values()],
            mode="markers+text",
            text=list(positions.keys()),
            textposition="top center",
            textfont=dict(size=9),
            marker=dict(size=10, color="white", line=dict(color="#1565C0", width=2)),
            showlegend=False,
        )
    )

    if len(path) > 1:
        fig.add_trace(
            go.Scatter(
                x=[positions[n][0] for n in path],
                y=[positions[n][1] for n in path],
                mode="lines+markers",
                line=dict(color="#00E676", width=6),
                marker=dict(size=10, color="#00E676"),
                name="Selected Route",
            )
        )

    fig.update_layout(
        title="DURGAPUR DIGITAL TWIN — SCHEMATIC NETWORK (65 HUBS)",
        template="plotly_dark",
        height=600,
        margin=dict(l=20, r=20, t=50, b=20),
        xaxis=dict(visible=False),
        yaxis=dict(visible=False, scaleanchor="x"),
        paper_bgcolor="#101827",
        plot_bgcolor="#101827",
    )
    return fig


def draw_geo_map(H, path):
    G = st.session_state.graph
    path = path or []
    selected_edges = {frozenset((u, v)) for u, v in zip(path[:-1], path[1:])}
    fig = go.Figure()

    for u, v, data in H.edges(data=True):
        lat1, lon1 = G.nodes[u]["lat"], G.nodes[u]["lon"]
        lat2, lon2 = G.nodes[v]["lat"], G.nodes[v]["lon"]
        selected = frozenset((u, v)) in selected_edges
        color = (
            "#00E676"
            if selected
            else ("#FF5252" if data["congestion"] > 0.7 else ("#FFB300" if data["congestion"] > 0.4 else "#42A5F5"))
        )
        fig.add_trace(
            go.Scattermap(
                lat=[lat1, lat2],
                lon=[lon1, lon2],
                mode="lines",
                line=dict(color=color, width=5 if selected else 2),
                hoverinfo="text",
                text=f"{u} — {v} ({data['distance']} km | {data['congestion']*100:.1f}%)",
                showlegend=False,
            )
        )

    node_names = list(NODES.keys())
    fig.add_trace(
        go.Scattermap(
            lat=[NODES[n]["lat"] for n in node_names],
            lon=[NODES[n]["lon"] for n in node_names],
            mode="markers+text",
            text=node_names,
            textposition="top center",
            marker=dict(size=9, color="#FFFFFF"),
            name="Durgapur Hubs",
        )
    )

    if len(path) > 1:
        fig.add_trace(
            go.Scattermap(
                lat=[NODES[n]["lat"] for n in path],
                lon=[NODES[n]["lon"] for n in path],
                mode="lines+markers",
                line=dict(color="#00E676", width=6),
                marker=dict(size=11, color="#00E676"),
                name="Active Route",
            )
        )

    fig.update_layout(
        title="DURGAPUR GEOGRAPHIC DIGITAL TWIN",
        map=dict(style="open-street-map", center=dict(lat=23.5320, lon=87.3450), zoom=11.0),
        height=600,
        margin=dict(l=10, r=10, t=50, b=10),
        paper_bgcolor="#101827",
    )
    return fig


def build_zip_bytes():
    G = st.session_state.graph
    folder = tempfile.mkdtemp()
    files = {
        "IoT_Sensor_Report.csv": sensor_dataframe(),
        "Route_History.csv": pd.DataFrame(st.session_state.route_history),
        "Road_Network_Report.csv": pd.DataFrame(
            [
                {
                    "From": u,
                    "To": v,
                    "Distance (km)": data["distance"],
                    "Speed (km/h)": data["speed"],
                    "Congestion": data["congestion"],
                    "Risk": data["risk"],
                    "Incident": data["incident"],
                    "Manual Closure": data.get("manual_closure", False),
                    "Data Quality": data["quality"],
                }
                for u, v, data in G.edges(data=True)
            ]
        ),
    }
    for fname, df in files.items():
        df.to_csv(os.path.join(folder, fname), index=False)

    zip_path = os.path.join(folder, "Smart_Route_Finder_Reports.zip")
    with zipfile.ZipFile(zip_path, "w") as archive:
        for fname in files:
            archive.write(os.path.join(folder, fname), arcname=fname)

    with open(zip_path, "rb") as f:
        return f.read()


# ============================================================
# UI HEADER & SIDEBAR CONTROLS
# ============================================================

st.title("🧭 Smart Route Finder 6.0 — Durgapur Digital Twin")
st.caption(
    f"65 Hubs • {len(ROADS)} Road Links • AI Test R²: {MODEL_R2:.3f} (MAE: {MODEL_MAE:.3f}) • IST: {now_ist()}"
)

sorted_locations = sorted(NODES.keys())
hour_choices = ["Live Clock"] + [str(h) for h in range(24)]

with st.sidebar:
    st.header("Routing & Simulation Controls")
    source = st.selectbox("Source", sorted_locations, index=sorted_locations.index("Benachity"))
    destination = st.selectbox(
        "Destination", sorted_locations, index=sorted_locations.index("City Center")
    )
    waypoints = st.multiselect("Optional Intermediate Stops", sorted_locations, default=[])

    algorithm = st.radio("Algorithm", ["Dijkstra", "A*"], index=1)
    strategy = st.selectbox("Optimization Strategy", ["Fastest", "Shortest", "Safest", "Balanced"], index=3)
    vehicle = st.selectbox("Vehicle Type", list(VEHICLES.keys()), index=0)

    weather = st.selectbox("Weather", ["Clear", "Cloudy", "Rain", "Heavy Rain"], index=0)
    hour_override = st.selectbox("Hour of Day (Peak: 8–10, 17–20)", hour_choices, index=0)
    block_incidents = st.checkbox("Block incident roads", value=False)
    low_quality = st.checkbox("Low quality data mode", value=False)
    closed_roads = st.multiselect("Manual Road Closures", ROAD_CHOICES, default=[])

    calc_clicked = st.button("🚀 Calculate Best Route", type="primary", use_container_width=True)
    refresh_clicked = st.button("📡 Refresh IoT Sensors", use_container_width=True)

if refresh_clicked:
    update_network(weather, incident_probability=5, hour_override=hour_override)
    apply_manual_closures(closed_roads)
    st.session_state.last_updated = now_ist()
    st.success(f"IoT sensors refreshed at {st.session_state.last_updated}")

if calc_clicked:
    try:
        update_network(weather, incident_probability=5, hour_override=hour_override)
        apply_manual_closures(closed_roads)

        stops = [source] + [w for w in waypoints if w != destination] + ([destination] if destination else [])
        if len(stops) > 2:
            ordered_stops, path, H = optimize_multi_stop(
                stops, algorithm, strategy, vehicle, block_incidents, low_quality
            )
            route_label = " ➔ ".join(ordered_stops)
        else:
            path, H = find_route(
                source, destination, algorithm, strategy, block_incidents, low_quality
            )
            route_label = f"{source} → {destination}"

        metrics = route_metrics(path, H, vehicle)
        st.session_state.active_path = path
        st.session_state.last_updated = now_ist()
        st.session_state.last_report = (
            f"**Visited Sequence:** {route_label}\n\n"
            f"**Full Node Path:** {' → '.join(path)}"
        )
        st.session_state.route_history.append(
            {
                "Time": st.session_state.last_updated,
                "Route": route_label,
                "Algorithm": algorithm,
                "Strategy": strategy,
                "Distance (km)": metrics["distance"],
                "Time (minutes)": metrics["time"],
                "Congestion (%)": metrics["congestion"],
                "Risk (%)": metrics["risk"],
            }
        )

        comp_rows = []
        for method in ["Fastest", "Shortest", "Safest", "Balanced"]:
            try:
                p, g_sub = find_route(
                    source, destination, "Dijkstra", method, block_incidents, low_quality, H=H
                )
                m = route_metrics(p, g_sub, vehicle)
                comp_rows.append(
                    {
                        "Strategy": method,
                        "Distance (km)": m["distance"],
                        "Time (minutes)": m["time"],
                        "Congestion (%)": m["congestion"],
                        "Risk (%)": m["risk"],
                    }
                )
            except ValueError:
                continue
        st.session_state.last_comparison_df = pd.DataFrame(comp_rows)

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Distance", f"{metrics['distance']} km")
        c2.metric("Est. Travel Time", f"{metrics['time']} min")
        c3.metric("Avg. Congestion", f"{metrics['congestion']}%")
        c4.metric("Avg. Risk", f"{metrics['risk']}%")
        st.markdown(st.session_state.last_report)
    except Exception as exc:
        st.error(str(exc))

H_current = active_graph(strategy, block_incidents, low_quality)

tab1, tab2, tab3, tab4 = st.tabs(
    ["🗺️ Route & Twin Map", "📊 Analytics", "📡 IoT Sensors", "📁 Export"]
)

with tab1:
    map_mode = st.radio("Map View", ["Schematic Network", "Geographic Map"], horizontal=True)
    if map_mode == "Schematic Network":
        st.plotly_chart(draw_schematic_map(H_current, st.session_state.active_path), use_container_width=True)
    else:
        st.plotly_chart(draw_geo_map(H_current, st.session_state.active_path), use_container_width=True)

    if not st.session_state.last_comparison_df.empty:
        st.subheader("Strategy Comparison (Origin → Destination)")
        st.dataframe(st.session_state.last_comparison_df, use_container_width=True)

with tab2:
    sensors_df = sensor_dataframe()
    top_cong = sensors_df.sort_values("Congestion (%)", ascending=False).head(25)
    top_veh = sensors_df.sort_values("Vehicle Count", ascending=False).head(25)

    fig_cong = go.Figure(go.Bar(x=top_cong["Road"], y=top_cong["Congestion (%)"], marker_color="#42A5F5"))
    fig_cong.update_layout(title="Top 25 Most Congested Roads", template="plotly_dark", height=380)
    st.plotly_chart(fig_cong, use_container_width=True)

    fig_veh = go.Figure(go.Bar(x=top_veh["Road"], y=top_veh["Vehicle Count"], marker_color="#26A69A"))
    fig_veh.update_layout(title="Top 25 IoT Vehicle Sensor Counts", template="plotly_dark", height=380)
    st.plotly_chart(fig_veh, use_container_width=True)

    st.subheader("Session Route History")
    st.dataframe(pd.DataFrame(st.session_state.route_history), use_container_width=True)

with tab3:
    st.subheader("Live Simulated IoT Road Telemetry")
    st.dataframe(sensor_dataframe(), use_container_width=True)

with tab4:
    st.subheader("Download Reports ZIP")
    st.download_button(
        label="📥 Download Smart_Route_Finder_Reports.zip",
        data=build_zip_bytes(),
        file_name="Smart_Route_Finder_Reports.zip",
        mime="application/zip",
    )
