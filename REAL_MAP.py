# ============================================================
# SMART ROUTE FINDER 9.0 (DURGAPUR & BEYOND) | STREAMLIT APP
# Google-Maps-Style Routing + Real Road Geometry (Free OSRM)
# + Alternatives + Live ETA + Turn-by-Turn + Zero API Keys
# ============================================================

import io
import math
import random
import urllib.parse
import warnings
import zipfile
from datetime import datetime, timedelta
from itertools import permutations
from zoneinfo import ZoneInfo

import networkx as nx
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import requests
import streamlit as st
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split

warnings.filterwarnings("ignore")
random.seed(42)
np.random.seed(42)

IST = ZoneInfo("Asia/Kolkata")
OSRM_BASE_URL = "https://router.project-osrm.org/route/v1"

st.set_page_config(
    page_title="Smart Route Finder 9.0 — Durgapur & Beyond",
    page_icon="🧭",
    layout="wide",
)

# ============================================================
# 1. DURGAPUR & OUTSIDE-DURGAPUR HUBS (105 LOCATIONS)
# ============================================================

NODES = {
    # --- Central & Commercial Core ---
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
    "Durgapur Bus Terminus": {"lat": 23.5446, "lon": 87.3463, "pos": (4.35, 4.78)},
    # --- Bidhannagar, Fuljhore & North-East ---
    "Sec-1 Bidhannagar": {"lat": 23.5515, "lon": 87.3580, "pos": (5.8, 5.5)},
    "Bidhannagar": {"lat": 23.5490, "lon": 87.3660, "pos": (6.5, 4.8)},
    "Bidhannagar Bus Stand": {"lat": 23.5498, "lon": 87.3685, "pos": (6.7, 5.0)},
    "Sec-2 Bidhannagar": {"lat": 23.5465, "lon": 87.3740, "pos": (7.1, 4.2)},
    "Sec-2B Bidhannagar": {"lat": 23.5430, "lon": 87.3790, "pos": (7.6, 3.7)},
    "Sec-3 Bidhannagar": {"lat": 23.5535, "lon": 87.3650, "pos": (6.4, 5.9)},
    "Prantika": {"lat": 23.5575, "lon": 87.3720, "pos": (7.4, 6.6)},
    "Fuljhore": {"lat": 23.5530, "lon": 87.3820, "pos": (8.2, 5.6)},
    "Fuljhore More": {"lat": 23.5555, "lon": 87.3880, "pos": (8.8, 6.1)},
    "BCET Campus": {"lat": 23.5510, "lon": 87.3775, "pos": (7.7, 5.2)},
    "IQ City": {"lat": 23.5620, "lon": 87.3890, "pos": (9.0, 7.2)},
    "Sovapur": {"lat": 23.5680, "lon": 87.3940, "pos": (9.6, 8.2)},
    "Malandighi": {"lat": 23.5780, "lon": 87.4050, "pos": (10.8, 9.5)},
    "Arrah Kalinagar": {"lat": 23.5610, "lon": 87.3620, "pos": (6.2, 7.2)},
    "Shibpur": {"lat": 23.5710, "lon": 87.3750, "pos": (7.6, 8.6)},
    "Jemua": {"lat": 23.5660, "lon": 87.3830, "pos": (8.4, 7.8)},
    "Kharibari": {"lat": 23.5740, "lon": 87.3910, "pos": (9.2, 8.9)},
    # --- Muchipara, DPL & East NH-19 Corridor ---
    "Muchipara": {"lat": 23.5350, "lon": 87.3760, "pos": (7.8, 2.2)},
    "Bidhan Pally": {"lat": 23.5385, "lon": 87.3710, "pos": (7.2, 2.8)},
    "DPL Colony Gate": {"lat": 23.5345, "lon": 87.3860, "pos": (8.8, 3.3)},
    "DPL Township": {"lat": 23.5320, "lon": 87.3920, "pos": (9.4, 3.6)},
    "DTPS": {"lat": 23.5410, "lon": 87.4020, "pos": (10.2, 5.2)},
    "Bamunara": {"lat": 23.5280, "lon": 87.4010, "pos": (10.3, 2.7)},
    "Banskopa": {"lat": 23.5210, "lon": 87.4120, "pos": (11.2, 2.0)},
    "Gopalpur": {"lat": 23.5270, "lon": 87.4280, "pos": (12.2, 3.2)},
    "Rajbandh": {"lat": 23.5160, "lon": 87.4380, "pos": (13.0, 1.4)},
    "Kanksa More": {"lat": 23.5140, "lon": 87.4620, "pos": (14.6, 0.8)},
    "Panagarh Industrial Hub": {"lat": 23.4820, "lon": 87.4650, "pos": (15.3, -0.8)},
    "Panagarh More": {"lat": 23.4680, "lon": 87.4620, "pos": (15.1, -1.7)},
    "Panagarh Bazar": {"lat": 23.4550, "lon": 87.4680, "pos": (15.5, -2.5)},
    "Budbud Link": {"lat": 23.4380, "lon": 87.5350, "pos": (17.5, -4.2)},
    # --- Station, Sagarbhanga & South Corridor ---
    "Sagarbhanga": {"lat": 23.5290, "lon": 87.3510, "pos": (4.8, 2.2)},
    "Tilak Road": {"lat": 23.5260, "lon": 87.3550, "pos": (5.1, 1.5)},
    "Durgapur Medical Zone": {"lat": 23.5255, "lon": 87.3585, "pos": (5.6, 1.2)},
    "Shastri Nagar": {"lat": 23.5235, "lon": 87.3500, "pos": (4.7, 0.8)},
    "Station Feeder More": {"lat": 23.5215, "lon": 87.3530, "pos": (4.95, 0.2)},
    "DGP Station": {"lat": 23.5190, "lon": 87.3580, "pos": (5.4, -0.5)},
    "Station Bazar": {"lat": 23.5165, "lon": 87.3540, "pos": (5.0, -1.1)},
    "Gopalmath": {"lat": 23.5110, "lon": 87.3690, "pos": (6.6, -1.6)},
    "Angadpur": {"lat": 23.5040, "lon": 87.3520, "pos": (4.9, -2.3)},
    "Damodar Ghat": {"lat": 23.4850, "lon": 87.3120, "pos": (5.2, -3.2)},
    "Durgapur Barrage": {"lat": 23.4770, "lon": 87.3036, "pos": (4.8, -3.8)},
    "Barjora Link": {"lat": 23.4620, "lon": 87.2950, "pos": (4.0, -5.0)},
    # --- Steel Township (Zones, Sepco, Benachity) ---
    "Sepco": {"lat": 23.5380, "lon": 87.3260, "pos": (2.2, 3.6)},
    "C-Zone": {"lat": 23.5250, "lon": 87.3340, "pos": (3.2, 1.4)},
    "C-Zone Market": {"lat": 23.5280, "lon": 87.3300, "pos": (2.8, 2.0)},
    "Edison Road": {"lat": 23.5320, "lon": 87.3210, "pos": (1.8, 2.5)},
    "A-Zone": {"lat": 23.5240, "lon": 87.3120, "pos": (1.0, 1.5)},
    "A-Zone Main Market": {"lat": 23.5220, "lon": 87.3180, "pos": (1.5, 1.1)},
    "Chandidas Market": {"lat": 23.5265, "lon": 87.3150, "pos": (1.3, 1.9)},
    "B-Zone": {"lat": 23.5320, "lon": 87.3020, "pos": (-0.2, 2.8)},
    "B-Zone More": {"lat": 23.5340, "lon": 87.2980, "pos": (-0.5, 3.1)},
    "Anand Vihar": {"lat": 23.5355, "lon": 87.3080, "pos": (0.4, 3.3)},
    "Bhattacharjee More": {"lat": 23.5430, "lon": 87.3140, "pos": (0.3, 3.9)},
    "Benachity": {"lat": 23.5485, "lon": 87.3190, "pos": (0.8, 4.8)},
    "Benachity Bazar": {"lat": 23.5495, "lon": 87.3215, "pos": (1.05, 5.0)},
    "54 Feet Road": {"lat": 23.5515, "lon": 87.3250, "pos": (1.4, 5.4)},
    "Kaliganj": {"lat": 23.5550, "lon": 87.3330, "pos": (2.4, 6.0)},
    "Srinagar Pally": {"lat": 23.5535, "lon": 87.3120, "pos": (0.2, 5.8)},
    # --- North-West, NIT & Waria ---
    "Mamra": {"lat": 23.5560, "lon": 87.3020, "pos": (1.4, 6.8)},
    "Mamra Bazar": {"lat": 23.5585, "lon": 87.3060, "pos": (1.8, 7.2)},
    "Waria": {"lat": 23.5620, "lon": 87.3160, "pos": (2.6, 7.8)},
    "Waria Station": {"lat": 23.5665, "lon": 87.3120, "pos": (2.2, 8.5)},
    "NIT Durgapur": {"lat": 23.5480, "lon": 87.2910, "pos": (-0.6, 5.6)},
    "CMERI Colony": {"lat": 23.5445, "lon": 87.2950, "pos": (-0.3, 4.9)},
    "Dhandabag": {"lat": 23.5540, "lon": 87.2850, "pos": (-1.4, 6.5)},
    "Recol Colony": {"lat": 23.5515, "lon": 87.2965, "pos": (-0.1, 6.1)},
    "Ukhra Link": {"lat": 23.5680, "lon": 87.2780, "pos": (-2.2, 8.2)},
    # --- Industrial Belt & West NH-19 Corridor ---
    "Bhiringi": {"lat": 23.5365, "lon": 87.2870, "pos": (-1.8, 3.8)},
    "Bhiringi More": {"lat": 23.5395, "lon": 87.2895, "pos": (-1.5, 4.3)},
    "DSP Township": {"lat": 23.5160, "lon": 87.2840, "pos": (-1.6, 0.8)},
    "Alloy Steels Plant": {"lat": 23.5120, "lon": 87.2980, "pos": (0.0, -0.4)},
    "Durgapur Steel Plant": {"lat": 23.5030, "lon": 87.2720, "pos": (-1.8, -2.0)},
    "Coke Oven": {"lat": 23.5090, "lon": 87.2650, "pos": (-2.6, -1.1)},
    "Oyaria": {"lat": 23.5490, "lon": 87.2680, "pos": (-3.0, 5.2)},
    "Andal More": {"lat": 23.5550, "lon": 87.2550, "pos": (-3.7, 5.7)},
    "Andal Airport": {"lat": 23.5615, "lon": 87.2420, "pos": (-4.5, 6.2)},
    "Raniganj Bypass Link": {"lat": 23.5585, "lon": 87.2280, "pos": (-5.3, 6.7)},
    # --- Outside Durgapur (Regional Cities & Corridors) ---
    "Raniganj": {"lat": 23.6210, "lon": 87.1150, "pos": (-7.5, 8.2)},
    "Asansol": {"lat": 23.6739, "lon": 86.9524, "pos": (-10.5, 9.8)},
    "Kulti": {"lat": 23.7330, "lon": 86.8500, "pos": (-12.5, 11.2)},
    "Barakar": {"lat": 23.7250, "lon": 86.8150, "pos": (-13.4, 11.0)},
    "Dhanbad": {"lat": 23.7957, "lon": 86.4304, "pos": (-17.5, 13.0)},
    "Galsi": {"lat": 23.3380, "lon": 87.6880, "pos": (20.2, -6.5)},
    "Bardhaman": {"lat": 23.2324, "lon": 87.8615, "pos": (23.5, -9.0)},
    "Bolpur Santiniketan": {"lat": 23.6687, "lon": 87.6828, "pos": (18.5, 7.5)},
    "Suri": {"lat": 23.9050, "lon": 87.5260, "pos": (15.5, 13.5)},
    "Bankura": {"lat": 23.2324, "lon": 87.0784, "pos": (1.5, -9.5)},
    "Bishnupur": {"lat": 23.0679, "lon": 87.3199, "pos": (6.0, -12.0)},
    "Purulia": {"lat": 23.3322, "lon": 86.3616, "pos": (-14.0, -7.5)},
    "Kharagpur": {"lat": 22.3460, "lon": 87.2320, "pos": (5.0, -18.5)},
    "Kolkata (Howrah / Esplanade)": {"lat": 22.5839, "lon": 88.3428, "pos": (30.5, -16.0)},
    "Kolkata Airport (CCU)": {"lat": 22.6547, "lon": 88.4467, "pos": (32.0, -14.5)},
    "Siliguri": {"lat": 26.7271, "lon": 88.3953, "pos": (29.0, 24.0)},
}

# Tuple format: (u, v, distance_km, road_type) where road_type in {"highway", "arterial", "local"}
RAW_ROADS = [
    # Central Core
    ("City Center", "Junction Mall", 0.8, "arterial"),
    ("City Center", "Ambuja", 1.5, "arterial"),
    ("City Center", "Recol Park", 0.9, "local"),
    ("City Center", "Gandhi More", 1.1, "arterial"),
    ("City Center", "Uday Nagar", 1.0, "local"),
    ("City Center", "Subhash Pally", 0.9, "local"),
    ("City Center", "Clock Tower", 0.4, "local"),
    ("City Center", "Durgapur Bus Terminus", 0.3, "arterial"),
    ("City Center", "Sepco", 2.7, "arterial"),
    ("Durgapur Bus Terminus", "Junction Mall", 0.5, "arterial"),
    ("Durgapur Bus Terminus", "Clock Tower", 0.2, "local"),
    ("Junction Mall", "Ambuja", 0.9, "arterial"),
    ("Junction Mall", "Uday Nagar", 1.1, "local"),
    ("Junction Mall", "Clock Tower", 0.5, "local"),
    ("Recol Park", "Purbachal", 1.0, "local"),
    ("Recol Park", "Sec-1 Bidhannagar", 1.2, "arterial"),
    ("Gandhi More", "Purbachal", 1.1, "local"),
    ("Gandhi More", "Mahatma Gandhi More", 1.0, "arterial"),
    ("Gandhi More", "Kaliganj", 1.6, "local"),
    ("Gandhi More", "54 Feet Road", 1.9, "arterial"),
    ("Subhash Pally", "Mahatma Gandhi More", 0.8, "local"),
    ("Subhash Pally", "Uday Nagar", 0.9, "local"),
    ("Uday Nagar", "Sagarbhanga", 1.7, "arterial"),
    # Bidhannagar & North-East
    ("Sec-1 Bidhannagar", "Bidhannagar", 1.1, "arterial"),
    ("Sec-1 Bidhannagar", "Sec-3 Bidhannagar", 0.9, "local"),
    ("Sec-1 Bidhannagar", "Prantika", 1.9, "local"),
    ("Sec-1 Bidhannagar", "Arrah Kalinagar", 1.8, "local"),
    ("Sec-3 Bidhannagar", "Bidhannagar", 0.8, "local"),
    ("Sec-3 Bidhannagar", "Prantika", 1.1, "local"),
    ("Sec-3 Bidhannagar", "Arrah Kalinagar", 1.4, "local"),
    ("Ambuja", "Bidhannagar", 1.8, "arterial"),
    ("Ambuja", "Sagarbhanga", 1.6, "arterial"),
    ("Bidhannagar", "Bidhannagar Bus Stand", 0.4, "arterial"),
    ("Bidhannagar Bus Stand", "Sec-2 Bidhannagar", 1.4, "arterial"),
    ("Bidhannagar", "Sec-2 Bidhannagar", 1.8, "arterial"),
    ("Bidhannagar", "Prantika", 1.6, "local"),
    ("Bidhannagar", "Fuljhore", 2.1, "arterial"),
    ("Bidhannagar", "BCET Campus", 1.3, "local"),
    ("Bidhannagar", "Bidhan Pally", 1.7, "local"),
    ("Sec-2 Bidhannagar", "Sec-2B Bidhannagar", 1.1, "local"),
    ("Sec-2 Bidhannagar", "Muchipara", 2.1, "arterial"),
    ("Sec-2B Bidhannagar", "Muchipara", 1.5, "local"),
    ("Sec-2B Bidhannagar", "DPL Colony Gate", 1.6, "local"),
    ("Prantika", "Fuljhore", 1.4, "local"),
    ("Prantika", "Arrah Kalinagar", 1.7, "local"),
    ("Fuljhore", "BCET Campus", 0.7, "local"),
    ("Fuljhore", "Fuljhore More", 0.9, "arterial"),
    ("Fuljhore", "DPL Township", 2.6, "arterial"),
    ("Fuljhore More", "DTPS", 2.1, "arterial"),
    ("Fuljhore More", "IQ City", 1.4, "arterial"),
    ("Fuljhore More", "Jemua", 1.6, "local"),
    ("IQ City", "Sovapur", 1.5, "local"),
    ("IQ City", "Jemua", 1.1, "local"),
    ("Sovapur", "Malandighi", 2.4, "local"),
    ("Sovapur", "Kharibari", 1.4, "local"),
    ("Arrah Kalinagar", "Shibpur", 2.1, "local"),
    ("Shibpur", "Sovapur", 2.6, "local"),
    ("Shibpur", "Jemua", 1.2, "local"),
    ("Jemua", "Kharibari", 1.5, "local"),
    ("Kharibari", "Malandighi", 1.8, "local"),
    # Muchipara, DPL & East NH-19
    ("Bidhan Pally", "Muchipara", 1.2, "local"),
    ("Bidhan Pally", "DPL Colony Gate", 1.9, "local"),
    ("DPL Colony Gate", "Muchipara", 1.4, "local"),
    ("DPL Colony Gate", "DPL Township", 1.1, "arterial"),
    ("Muchipara", "DPL Township", 2.5, "arterial"),
    ("Muchipara", "Bamunara", 2.8, "highway"),
    ("Muchipara", "DGP Station", 2.9, "arterial"),
    ("Muchipara", "Gopalmath", 3.1, "highway"),
    ("DPL Township", "DTPS", 1.8, "arterial"),
    ("DPL Township", "Bamunara", 1.4, "arterial"),
    ("DTPS", "Gopalpur", 3.2, "local"),
    ("Bamunara", "Banskopa", 1.9, "highway"),
    ("Banskopa", "Gopalpur", 2.2, "local"),
    ("Banskopa", "Rajbandh", 3.1, "highway"),
    ("Gopalpur", "Rajbandh", 2.4, "local"),
    ("Rajbandh", "Kanksa More", 2.8, "highway"),
    ("Kanksa More", "Panagarh More", 6.2, "highway"),
    ("Panagarh More", "Panagarh Bazar", 1.6, "arterial"),
    ("Panagarh More", "Panagarh Industrial Hub", 1.9, "highway"),
    ("Panagarh Industrial Hub", "Kanksa More", 4.3, "highway"),
    ("Panagarh More", "Budbud Link", 8.5, "highway"),
    # Station, Sagarbhanga & South
    ("Sagarbhanga", "Tilak Road", 0.8, "arterial"),
    ("Sagarbhanga", "Shastri Nagar", 1.7, "arterial"),
    ("Sagarbhanga", "C-Zone Market", 2.1, "local"),
    ("Tilak Road", "Durgapur Medical Zone", 0.5, "local"),
    ("Durgapur Medical Zone", "DGP Station", 1.5, "arterial"),
    ("Tilak Road", "Station Feeder More", 1.4, "arterial"),
    ("Shastri Nagar", "Station Feeder More", 0.7, "arterial"),
    ("Shastri Nagar", "DGP Station", 1.3, "arterial"),
    ("Station Feeder More", "DGP Station", 0.9, "arterial"),
    ("DGP Station", "Station Bazar", 0.8, "local"),
    ("DGP Station", "C-Zone", 3.4, "arterial"),
    ("Station Bazar", "Gopalmath", 2.1, "arterial"),
    ("Station Bazar", "Angadpur", 1.9, "arterial"),
    ("Angadpur", "Damodar Ghat", 3.6, "local"),
    ("Damodar Ghat", "Durgapur Barrage", 1.8, "local"),
    ("Durgapur Barrage", "Barjora Link", 2.6, "highway"),
    # Steel Township & Benachity
    ("Mahatma Gandhi More", "Sepco", 1.4, "arterial"),
    ("Mahatma Gandhi More", "Benachity", 2.2, "arterial"),
    ("Sepco", "C-Zone Market", 1.6, "arterial"),
    ("Sepco", "Edison Road", 1.4, "local"),
    ("Sepco", "Bhattacharjee More", 1.6, "arterial"),
    ("Sepco", "54 Feet Road", 1.8, "arterial"),
    ("C-Zone Market", "C-Zone", 1.0, "local"),
    ("C-Zone", "A-Zone Main Market", 2.1, "local"),
    ("C-Zone", "A-Zone", 2.8, "arterial"),
    ("Edison Road", "Chandidas Market", 1.2, "local"),
    ("Edison Road", "Anand Vihar", 1.5, "local"),
    ("A-Zone", "Chandidas Market", 0.9, "local"),
    ("A-Zone", "A-Zone Main Market", 0.8, "local"),
    ("A-Zone Main Market", "Alloy Steels Plant", 2.8, "arterial"),
    ("A-Zone", "B-Zone", 2.2, "arterial"),
    ("A-Zone", "Alloy Steels Plant", 2.1, "arterial"),
    ("Chandidas Market", "Bhattacharjee More", 2.2, "local"),
    ("B-Zone", "Anand Vihar", 1.1, "local"),
    ("B-Zone", "B-Zone More", 0.7, "arterial"),
    ("B-Zone", "Bhiringi", 2.0, "arterial"),
    ("B-Zone", "DSP Township", 2.6, "arterial"),
    ("Anand Vihar", "Bhattacharjee More", 1.3, "local"),
    ("Bhattacharjee More", "Benachity", 1.2, "arterial"),
    ("Benachity", "Benachity Bazar", 0.4, "local"),
    ("Benachity", "54 Feet Road", 1.1, "arterial"),
    ("Benachity", "Srinagar Pally", 1.2, "local"),
    ("Benachity", "CMERI Colony", 2.6, "arterial"),
    ("Benachity Bazar", "54 Feet Road", 0.8, "local"),
    ("54 Feet Road", "Kaliganj", 1.3, "arterial"),
    ("Kaliganj", "Waria", 2.3, "arterial"),
    ("Srinagar Pally", "Mamra", 1.4, "local"),
    # North-West, NIT & Waria
    ("Mamra", "Mamra Bazar", 0.8, "local"),
    ("Mamra", "Recol Colony", 1.2, "local"),
    ("Mamra", "NIT Durgapur", 2.2, "arterial"),
    ("Mamra", "Dhandabag", 1.9, "local"),
    ("Mamra Bazar", "Waria", 1.5, "local"),
    ("Waria", "Waria Station", 1.1, "local"),
    ("Recol Colony", "NIT Durgapur", 1.0, "local"),
    ("NIT Durgapur", "CMERI Colony", 0.9, "local"),
    ("NIT Durgapur", "Dhandabag", 1.3, "local"),
    ("NIT Durgapur", "Bhiringi More", 1.5, "arterial"),
    ("CMERI Colony", "Bhiringi More", 1.2, "local"),
    ("Dhandabag", "Oyaria", 2.2, "local"),
    ("Dhandabag", "Ukhra Link", 2.5, "local"),
    ("Ukhra Link", "Andal More", 3.4, "highway"),
    # Industrial Belt & West NH-19
    ("B-Zone More", "Bhiringi", 1.4, "arterial"),
    ("B-Zone More", "Bhiringi More", 1.5, "arterial"),
    ("Bhiringi More", "Bhiringi", 0.8, "local"),
    ("Bhiringi More", "Oyaria", 2.4, "arterial"),
    ("Bhiringi", "DSP Township", 2.9, "arterial"),
    ("DSP Township", "Alloy Steels Plant", 2.4, "arterial"),
    ("DSP Township", "Durgapur Steel Plant", 2.2, "arterial"),
    ("DSP Township", "Coke Oven", 2.3, "arterial"),
    ("Alloy Steels Plant", "Durgapur Steel Plant", 3.0, "arterial"),
    ("Durgapur Steel Plant", "Coke Oven", 1.5, "arterial"),
    ("Oyaria", "Andal More", 1.8, "highway"),
    ("Andal More", "Andal Airport", 2.1, "highway"),
    ("Andal More", "Raniganj Bypass Link", 3.4, "highway"),
    # Outside-Durgapur Regional Highway & Arterial Links
    ("Raniganj Bypass Link", "Raniganj", 14.5, "highway"),
    ("Ukhra Link", "Raniganj", 19.0, "arterial"),
    ("Raniganj", "Asansol", 19.5, "highway"),
    ("Asansol", "Kulti", 13.0, "highway"),
    ("Kulti", "Barakar", 4.5, "highway"),
    ("Barakar", "Dhanbad", 43.0, "highway"),
    ("Asansol", "Purulia", 76.0, "arterial"),
    ("Raniganj", "Bankura", 48.0, "arterial"),
    ("Barjora Link", "Bankura", 36.0, "highway"),
    ("Bankura", "Bishnupur", 33.5, "highway"),
    ("Bishnupur", "Kharagpur", 89.0, "highway"),
    ("Bankura", "Purulia", 84.0, "arterial"),
    ("Malandighi", "Bolpur Santiniketan", 36.0, "arterial"),
    ("Panagarh More", "Bolpur Santiniketan", 42.0, "arterial"),
    ("Bolpur Santiniketan", "Suri", 34.0, "arterial"),
    ("Budbud Link", "Galsi", 20.5, "highway"),
    ("Galsi", "Bardhaman", 23.0, "highway"),
    ("Bardhaman", "Bolpur Santiniketan", 56.0, "arterial"),
    ("Bardhaman", "Kolkata (Howrah / Esplanade)", 102.0, "highway"),
    ("Bardhaman", "Kolkata Airport (CCU)", 106.0, "highway"),
    ("Kolkata (Howrah / Esplanade)", "Kolkata Airport (CCU)", 16.5, "arterial"),
    ("Suri", "Siliguri", 365.0, "highway"),
    ("Bolpur Santiniketan", "Siliguri", 392.0, "highway"),
]


def haversine_km(lat1, lon1, lat2, lon2):
    radius = 6371.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dlat = math.radians(lat2 - lat1)
    dlon = math.radians(lon2 - lon1)
    a = (
        math.sin(dlat / 2) ** 2
        + math.cos(p1) * math.cos(p2) * math.sin(dlon / 2) ** 2
    )
    return 2 * radius * math.atan2(math.sqrt(a), math.sqrt(1 - a))


def build_verified_roads(nodes_dict, raw_roads):
    winding_defaults = {"highway": 1.15, "arterial": 1.25, "local": 1.35}
    verified = []
    audit_rows = []

    for u, v, given_dist, road_type in raw_roads:
        if u not in nodes_dict or v not in nodes_dict:
            continue
        n1, n2 = nodes_dict[u], nodes_dict[v]
        straight_km = haversine_km(n1["lat"], n1["lon"], n2["lat"], n2["lon"])
        min_realistic = round(max(straight_km * 1.08, 0.15), 2)
        max_realistic = round(max(straight_km * 2.2, min_realistic + 0.2), 2)

        if given_dist < min_realistic or given_dist > max_realistic:
            corrected = round(
                max(straight_km * winding_defaults.get(road_type, 1.25), 0.15), 2
            )
            status = "Corrected"
        else:
            corrected = round(float(given_dist), 2)
            status = "Verified"

        verified.append((u, v, corrected, road_type))
        audit_rows.append(
            {
                "Road": f"{u} — {v}",
                "Type": road_type,
                "Straight-Line (km)": round(straight_km, 2),
                "Original (km)": round(float(given_dist), 2),
                "Active (km)": corrected,
                "Status": status,
            }
        )

    return verified, pd.DataFrame(audit_rows)


ROADS, DISTANCE_AUDIT_DF = build_verified_roads(NODES, RAW_ROADS)
ROAD_CHOICES = [f"{u} — {v}" for u, v, _, _ in ROADS]
SORTED_LOCATIONS = sorted(NODES.keys())

VEHICLES = {
    "Car": {"max_speed": 55, "fuel_l_per_km": 0.065, "kwh_per_km": 0.16, "osrm_profile": "driving"},
    "Bike": {"max_speed": 50, "fuel_l_per_km": 0.025, "kwh_per_km": 0.05, "osrm_profile": "driving"},
    "Bus": {"max_speed": 42, "fuel_l_per_km": 0.24, "kwh_per_km": 0.85, "osrm_profile": "driving"},
    "Emergency Vehicle": {"max_speed": 75, "fuel_l_per_km": 0.14, "kwh_per_km": 0.35, "osrm_profile": "driving"},
    "Bicycle": {"max_speed": 20, "fuel_l_per_km": 0.0, "kwh_per_km": 0.0, "osrm_profile": "cycling"},
    "Walking": {"max_speed": 5, "fuel_l_per_km": 0.0, "kwh_per_km": 0.0, "osrm_profile": "walking"},
}


def now_ist():
    return datetime.now(IST).strftime("%d-%m-%Y %I:%M:%S %p IST")


@st.cache_resource(show_spinner=False)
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
    for u, v, distance, road_type in ROADS:
        base_speed = (
            rng.randint(55, 75)
            if road_type == "highway"
            else (rng.randint(32, 48) if road_type == "arterial" else rng.randint(22, 35))
        )
        graph.add_edge(
            u,
            v,
            distance=distance,
            road_type=road_type,
            base_speed=base_speed,
            speed=base_speed,
            capacity=rng.randint(60, 100),
            congestion=0.2,
            risk=round(rng.uniform(0.05, 0.35), 2),
            incident=False,
            manual_closure=False,
            sensor=rng.randint(20, 80),
            quality=0.9,
        )
    return graph


def init_session_state():
    if "rf_graph" not in st.session_state:
        st.session_state.rf_graph = build_base_graph()
    if "rf_history" not in st.session_state:
        st.session_state.rf_history = []
    if "rf_active_path" not in st.session_state:
        st.session_state.rf_active_path = []
    if "rf_alt_paths" not in st.session_state:
        st.session_state.rf_alt_paths = []
    if "rf_road_coords" not in st.session_state:
        st.session_state.rf_road_coords = []
    if "rf_report" not in st.session_state:
        st.session_state.rf_report = (
            "Select origin & destination (inside or outside Durgapur) and click **Calculate Best Route**."
        )
    if "rf_comp_df" not in st.session_state:
        st.session_state.rf_comp_df = pd.DataFrame()
    if "rf_steps_df" not in st.session_state:
        st.session_state.rf_steps_df = pd.DataFrame()
    if "rf_metrics" not in st.session_state:
        st.session_state.rf_metrics = None
    if "rf_status" not in st.session_state:
        st.session_state.rf_status = f"Ready • IST: {now_ist()}"


def update_network(
    G,
    weather="Clear",
    incident_probability=5,
    hour_override="Live Clock",
    traffic_multiplier=1.0,
):
    hour = (
        datetime.now(IST).hour
        if hour_override == "Live Clock"
        else int(hour_override)
    )
    day = datetime.now(IST).weekday()
    weather_factor = {
        "Clear": 0.10,
        "Cloudy": 0.30,
        "Rain": 0.65,
        "Heavy Rain": 0.90,
    }.get(weather, 0.10)
    peak = int(hour in [8, 9, 10, 17, 18, 19, 20])

    for _, _, data in G.edges(data=True):
        base_vehicles = random.randint(10, 220)
        vehicles = int(np.clip(round(base_vehicles * traffic_multiplier), 5, 400))
        incident = random.random() < (incident_probability / 100.0)
        pred = MODEL.predict(
            [[hour, day, vehicles, weather_factor, data["capacity"], int(incident), peak]]
        )[0]
        surge_adj = pred * (0.85 + 0.15 * traffic_multiplier)
        data["congestion"] = float(np.clip(surge_adj, 0.05, 1.0))
        data["incident"] = incident
        data["sensor"] = vehicles
        base_spd = data.get("base_speed", 45)
        data["speed"] = max(10, int(base_spd * (1 - data["congestion"] * 0.60)))
        data["quality"] = round(random.uniform(0.65, 1.0), 2)


def apply_manual_closures(G, closed_roads):
    closed_set = set(closed_roads or [])
    for u, v, data in G.edges(data=True):
        data["manual_closure"] = (f"{u} — {v}" in closed_set) or (
            f"{v} — {u}" in closed_set
        )


def sensor_dataframe(G):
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
                "Type": data.get("road_type", "arterial"),
                "Distance (km)": data["distance"],
                "Vehicle Count": data["sensor"],
                "Congestion (%)": round(data["congestion"] * 100, 1),
                "Speed (km/h)": data["speed"],
                "Risk (%)": round(data["risk"] * 100, 1),
                "Status": status,
                "Data Quality (%)": round(data["quality"] * 100, 1),
            }
        )
    return pd.DataFrame(rows)


def strategy_weights(strategy, custom_weights):
    if strategy == "Fastest":
        return {"time": 2.5, "distance": 0.4, "congestion": 0.8, "risk": 0.4}
    if strategy == "Shortest":
        return {"time": 0.3, "distance": 3.0, "congestion": 0.3, "risk": 0.3}
    if strategy == "Safest":
        return {"time": 0.5, "distance": 0.6, "congestion": 0.8, "risk": 3.2}
    if strategy == "Custom Weights":
        return custom_weights
    return {"time": 1.0, "distance": 1.0, "congestion": 1.3, "risk": 1.1}


def edge_cost(data, strategy, custom_weights, road_pref, drive_mode, low_quality=False):
    distance = data["distance"]
    speed = 25 if low_quality else max(data["speed"], 5)
    congestion = 0.5 if low_quality else data["congestion"]
    risk = data["risk"]
    road_type = data.get("road_type", "arterial")

    w = strategy_weights(strategy, custom_weights)
    travel_min = (distance / speed) * 60.0

    cost = (
        w["time"] * travel_min
        + w["distance"] * (distance * 2.0)
        + w["congestion"] * (distance * (1.0 + congestion * 2.6))
        + w["risk"] * (distance * (1.0 + risk * 3.8))
    )

    if road_pref == "Prefer Arterial/NH":
        if road_type == "local":
            cost *= 1.4
        elif road_type == "highway":
            cost *= 0.85
    elif road_pref == "Prefer Local":
        if road_type in {"highway", "arterial"}:
            cost *= 1.25
        else:
            cost *= 0.88

    if drive_mode == "Fuel Saver":
        cost *= 1.0 + congestion * 0.45
    elif drive_mode == "Eco / EV":
        if speed > 55:
            cost *= 1.12
        cost *= 1.0 + congestion * 0.15

    return max(cost, 0.01)


def active_graph(
    G,
    strategy,
    block_incidents,
    low_quality,
    custom_weights=None,
    road_pref="Any Road",
    drive_mode="Standard",
    max_congestion_pct=100,
    max_risk_pct=100,
):
    H = nx.Graph()
    H.add_nodes_from(G.nodes(data=True))
    weights = custom_weights or {
        "time": 1.0,
        "distance": 1.0,
        "congestion": 1.3,
        "risk": 1.1,
    }

    for u, v, data in G.edges(data=True):
        if data.get("manual_closure"):
            continue
        if block_incidents and data["incident"]:
            continue
        if (data["congestion"] * 100.0) > max_congestion_pct:
            continue
        if (data["risk"] * 100.0) > max_risk_pct:
            continue
        new_data = data.copy()
        new_data["weight"] = edge_cost(
            data, strategy, weights, road_pref, drive_mode, low_quality
        )
        H.add_edge(u, v, **new_data)
    return H


def find_route(
    G,
    source,
    destination,
    algorithm,
    strategy,
    block_incidents,
    low_quality,
    H=None,
    custom_weights=None,
    road_pref="Any Road",
    drive_mode="Standard",
    max_congestion_pct=100,
    max_risk_pct=100,
):
    if H is None:
        H = active_graph(
            G,
            strategy,
            block_incidents,
            low_quality,
            custom_weights=custom_weights,
            road_pref=road_pref,
            drive_mode=drive_mode,
            max_congestion_pct=max_congestion_pct,
            max_risk_pct=max_risk_pct,
        )
    if source == destination:
        return [source], H
    if not nx.has_path(H, source, destination):
        raise ValueError(
            "No available route matches your current filters, road closures, or incident rules."
        )
    if algorithm == "Dijkstra":
        path = nx.dijkstra_path(H, source, destination, weight="weight")
    else:
        ratios = []
        for u, v, data in H.edges(data=True):
            geo_km = haversine_km(
                G.nodes[u]["lat"], G.nodes[u]["lon"], G.nodes[v]["lat"], G.nodes[v]["lon"]
            )
            if geo_km > 0:
                ratios.append(data["weight"] / geo_km)
        scale = min(ratios) if ratios else 0.0

        def heuristic(node, target):
            geo_km = haversine_km(
                G.nodes[node]["lat"],
                G.nodes[node]["lon"],
                G.nodes[target]["lat"],
                G.nodes[target]["lon"],
            )
            return scale * geo_km

        path = nx.astar_path(H, source, destination, heuristic=heuristic, weight="weight")
    return path, H


def find_k_shortest_paths(H, source, destination, k=3):
    if source == destination or not nx.has_path(H, source, destination):
        return []
    paths = []
    seen = set()
    try:
        gen = nx.shortest_simple_paths(H, source, destination, weight="weight")
        for p in gen:
            tup = tuple(p)
            if tup not in seen:
                seen.add(tup)
                paths.append(p)
            if len(paths) >= k:
                break
    except Exception:
        pass
    return paths


def optimize_multi_stop(
    G,
    stops,
    algorithm,
    strategy,
    vehicle,
    block_incidents,
    low_quality,
    custom_weights=None,
    road_pref="Any Road",
    drive_mode="Standard",
    max_congestion_pct=100,
    max_risk_pct=100,
):
    cleaned = []
    for s in stops or []:
        if s and s in NODES and s not in cleaned:
            cleaned.append(s)
    if len(cleaned) < 2:
        raise ValueError("Select at least 2 distinct locations.")

    H = active_graph(
        G,
        strategy,
        block_incidents,
        low_quality,
        custom_weights=custom_weights,
        road_pref=road_pref,
        drive_mode=drive_mode,
        max_congestion_pct=max_congestion_pct,
        max_risk_pct=max_risk_pct,
    )
    start = cleaned[0]
    middle = cleaned[1:]
    best_order = None
    best_cost = float("inf")
    best_path = []

    for perm in permutations(middle):
        order = [start] + list(perm)
        total_cost = 0.0
        full_path = []
        valid = True
        for a, b in zip(order[:-1], order[1:]):
            try:
                seg_path, _ = find_route(
                    G,
                    a,
                    b,
                    algorithm,
                    strategy,
                    block_incidents,
                    low_quality,
                    H=H,
                    custom_weights=custom_weights,
                    road_pref=road_pref,
                    drive_mode=drive_mode,
                    max_congestion_pct=max_congestion_pct,
                    max_risk_pct=max_risk_pct,
                )
                seg_metrics = route_metrics(seg_path, H, vehicle, drive_mode=drive_mode)
                total_cost += seg_metrics["time"]
                full_path.extend(seg_path if not full_path else seg_path[1:])
            except ValueError:
                valid = False
                break
        if valid and total_cost < best_cost:
            best_cost = total_cost
            best_order = order
            best_path = full_path

    if not best_order:
        raise ValueError("No valid path connects all selected stops under current rules.")
    return best_order, best_path, H


def fetch_osrm_road_geometry(path, vehicle):
    """Fetch real curved road coordinates from free public OSRM (no API key)."""
    if not path or len(path) < 2:
        return [(NODES[n]["lat"], NODES[n]["lon"]) for n in (path or [])], False

    profile = VEHICLES.get(vehicle, {}).get("osrm_profile", "driving")
    coords_str = ";".join(f"{NODES[n]['lon']},{NODES[n]['lat']}" for n in path)
    url = f"{OSRM_BASE_URL}/{profile}/{coords_str}?overview=full&geometries=geojson"

    try:
        resp = requests.get(url, timeout=8)
        if resp.status_code == 200:
            data = resp.json()
            routes = data.get("routes", [])
            if routes:
                line_coords = routes[0].get("geometry", {}).get("coordinates", [])
                if len(line_coords) >= 2:
                    latlon = [(float(pt[1]), float(pt[0])) for pt in line_coords]
                    return latlon, True
    except Exception:
        pass

    fallback = [(NODES[n]["lat"], NODES[n]["lon"]) for n in path]
    return fallback, False


def build_google_maps_link(path, vehicle):
    if not path or len(path) < 2:
        return ""
    origin = urllib.parse.quote(f"{NODES[path[0]]['lat']},{NODES[path[0]]['lon']}")
    dest = urllib.parse.quote(f"{NODES[path[-1]]['lat']},{NODES[path[-1]]['lon']}")
    travelmode = (
        "walking"
        if vehicle == "Walking"
        else ("bicycling" if vehicle == "Bicycle" else "driving")
    )
    waypoints_param = ""
    if len(path) > 2:
        wps = "|".join(f"{NODES[n]['lat']},{NODES[n]['lon']}" for n in path[1:-1])
        waypoints_param = f"&waypoints={urllib.parse.quote(wps)}"
    return (
        f"https://www.google.com/maps/dir/?api=1"
        f"&origin={origin}&destination={dest}{waypoints_param}&travelmode={travelmode}"
    )


def route_metrics(path, H, vehicle, drive_mode="Standard", departure_offset_mins=0):
    distance = travel_time = risk = congestion = fuel_used = energy_used = 0.0
    count = 0
    veh_cfg = VEHICLES[vehicle]

    for u, v in zip(path[:-1], path[1:]):
        data = H[u][v]
        d = data["distance"]
        distance += d
        eff_speed = max(5, min(data["speed"], veh_cfg["max_speed"]))
        travel_time += (d / eff_speed) * 60.0
        risk += data["risk"]
        congestion += data["congestion"]

        mode_mult = 1.0 + data["congestion"] * (
            0.35 if drive_mode == "Fuel Saver" else 0.15
        )
        fuel_used += d * veh_cfg["fuel_l_per_km"] * mode_mult
        energy_used += d * veh_cfg["kwh_per_km"] * (
            0.92 if drive_mode == "Eco / EV" else 1.0
        )
        count += 1

    dep_dt = datetime.now(IST) + timedelta(minutes=int(departure_offset_mins or 0))
    eta_dt = dep_dt + timedelta(minutes=travel_time)

    return {
        "distance": round(distance, 2),
        "time": round(travel_time, 1),
        "eta_str": eta_dt.strftime("%I:%M %p IST"),
        "risk": round((risk / count) * 100, 1) if count else 0.0,
        "congestion": round((congestion / count) * 100, 1) if count else 0.0,
        "fuel_l": round(fuel_used, 2),
        "energy_kwh": round(energy_used, 2),
        "roads": count,
    }


def step_breakdown_df(path, H, vehicle):
    rows = []
    veh_cfg = VEHICLES[vehicle]
    cum_km = 0.0
    cum_min = 0.0

    for idx, (u, v) in enumerate(zip(path[:-1], path[1:]), start=1):
        data = H[u][v]
        d = data["distance"]
        eff_speed = max(5, min(data["speed"], veh_cfg["max_speed"]))
        t_min = (d / eff_speed) * 60.0
        cum_km += d
        cum_min += t_min
        rows.append(
            {
                "Step": idx,
                "Direction": f"Head from {u} toward {v}",
                "Road Type": data.get("road_type", "arterial"),
                "Seg Dist (km)": round(d, 2),
                "Cum. Dist (km)": round(cum_km, 2),
                "Speed (km/h)": eff_speed,
                "Seg Time (min)": round(t_min, 1),
                "Cum. Time (min)": round(cum_min, 1),
                "Congestion (%)": round(data["congestion"] * 100, 1),
            }
        )
    return pd.DataFrame(rows)


def draw_map(G, H, path, road_coords=None, alt_paths=None, map_mode="Geographic Map"):
    path = path or []
    selected_edges = {frozenset((u, v)) for u, v in zip(path[:-1], path[1:])}
    fig = go.Figure()

    if map_mode == "Geographic Map":
        for u, v, data in H.edges(data=True):
            lat1, lon1 = G.nodes[u]["lat"], G.nodes[u]["lon"]
            lat2, lon2 = G.nodes[v]["lat"], G.nodes[v]["lon"]
            selected = frozenset((u, v)) in selected_edges
            color = (
                "#00E676"
                if selected
                else (
                    "#FF5252"
                    if data["congestion"] > 0.7
                    else ("#FFB300" if data["congestion"] > 0.4 else "#42A5F5")
                )
            )
            fig.add_trace(
                go.Scattermap(
                    lat=[lat1, lat2],
                    lon=[lon1, lon2],
                    mode="lines",
                    line=dict(color=color, width=4 if selected else 2),
                    hoverinfo="text",
                    text=(
                        f"{u} — {v} [{data.get('road_type', 'arterial')}] "
                        f"({data['distance']} km | {data['congestion']*100:.1f}%)"
                    ),
                    showlegend=False,
                )
            )

        for alt_i, ap in enumerate(alt_paths or [], start=2):
            if len(ap) > 1:
                a_lats = [NODES[n]["lat"] for n in ap]
                a_lons = [NODES[n]["lon"] for n in ap]
                fig.add_trace(
                    go.Scattermap(
                        lat=a_lats,
                        lon=a_lons,
                        mode="lines",
                        line=dict(color="#FFB300", width=4),
                        name=f"Alternative #{alt_i}",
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
                marker=dict(size=8, color="#FFFFFF"),
                name="Hubs",
            )
        )

        if road_coords and len(road_coords) > 1:
            lats = [pt[0] for pt in road_coords]
            lons = [pt[1] for pt in road_coords]
            fig.add_trace(
                go.Scattermap(
                    lat=lats,
                    lon=lons,
                    mode="lines",
                    line=dict(color="#00E676", width=6),
                    name="Selected Route (Road Track)",
                )
            )
            fig.add_trace(
                go.Scattermap(
                    lat=[NODES[n]["lat"] for n in path],
                    lon=[NODES[n]["lon"] for n in path],
                    mode="markers",
                    marker=dict(size=10, color="#00E676"),
                    name="Route Waypoints",
                )
            )
            center_lat = float(np.mean(lats))
            center_lon = float(np.mean(lons))
            span = max(max(lats) - min(lats), max(lons) - min(lons))
            zoom = (
                11.8
                if span < 0.15
                else (9.2 if span < 0.8 else (7.3 if span < 2.5 else 5.8))
            )
        elif len(path) > 1:
            lats = [NODES[n]["lat"] for n in path]
            lons = [NODES[n]["lon"] for n in path]
            fig.add_trace(
                go.Scattermap(
                    lat=lats,
                    lon=lons,
                    mode="lines+markers",
                    line=dict(color="#00E676", width=6),
                    marker=dict(size=11, color="#00E676"),
                    name="Active Route",
                )
            )
            center_lat = float(np.mean(lats))
            center_lon = float(np.mean(lons))
            span = max(max(lats) - min(lats), max(lons) - min(lons))
            zoom = (
                11.8
                if span < 0.15
                else (9.2 if span < 0.8 else (7.3 if span < 2.5 else 5.8))
            )
        else:
            center_lat, center_lon, zoom = 23.5350, 87.3450, 10.8

        fig.update_layout(
            title=f"GOOGLE-MAPS-STYLE GEOGRAPHIC VIEW ({len(NODES)} HUBS — ZERO API KEY)",
            map=dict(
                style="open-street-map",
                center=dict(lat=center_lat, lon=center_lon),
                zoom=zoom,
            ),
            height=580,
            margin=dict(l=10, r=10, t=50, b=10),
            paper_bgcolor="#101827",
        )
        return fig

    positions = nx.get_node_attributes(G, "pos")
    for u, v, data in H.edges(data=True):
        x1, y1 = positions[u]
        x2, y2 = positions[v]
        selected = frozenset((u, v)) in selected_edges
        color = (
            "#00E676"
            if selected
            else (
                "#FF5252"
                if data["congestion"] > 0.7
                else ("#FFB300" if data["congestion"] > 0.4 else "#42A5F5")
            )
        )
        fig.add_trace(
            go.Scatter(
                x=[x1, x2, None],
                y=[y1, y2, None],
                mode="lines",
                line=dict(color=color, width=5 if selected else 2),
                hovertemplate=(
                    f"{u} — {v} ({data.get('road_type', 'arterial')})<br>"
                    f"Distance: {data['distance']} km<br>"
                    f"Speed: {data['speed']} km/h<br>"
                    f"Congestion: {data['congestion']*100:.1f}%<extra></extra>"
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
            textfont=dict(size=8),
            marker=dict(size=9, color="white", line=dict(color="#1565C0", width=2)),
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
        title=f"SCHEMATIC NETWORK ({len(NODES)} HUBS)",
        template="plotly_dark",
        height=580,
        margin=dict(l=20, r=20, t=50, b=20),
        xaxis=dict(visible=False),
        yaxis=dict(visible=False, scaleanchor="x"),
        paper_bgcolor="#101827",
        plot_bgcolor="#101827",
    )
    return fig


def build_analytics_charts(G, route_history):
    sensors_df = sensor_dataframe(G)
    top_cong = sensors_df.sort_values("Congestion (%)", ascending=False).head(25)
    top_veh = sensors_df.sort_values("Vehicle Count", ascending=False).head(25)

    fig_cong = go.Figure(
        go.Bar(
            x=top_cong["Road"],
            y=top_cong["Congestion (%)"],
            marker_color="#42A5F5",
        )
    )
    fig_cong.update_layout(
        title="Top 25 Most Congested Roads", template="plotly_dark", height=350
    )

    fig_veh = go.Figure(
        go.Bar(
            x=top_veh["Road"],
            y=top_veh["Vehicle Count"],
            marker_color="#26A69A",
        )
    )
    fig_veh.update_layout(
        title="Top 25 IoT Vehicle Sensor Counts", template="plotly_dark", height=350
    )

    hist_df = pd.DataFrame(route_history) if route_history else pd.DataFrame()
    return fig_cong, fig_veh, hist_df


def build_zip_bytes(G, route_history):
    files = {
        "IoT_Sensor_Report.csv": sensor_dataframe(G),
        "Route_History.csv": pd.DataFrame(route_history),
        "Distance_Audit_Report.csv": DISTANCE_AUDIT_DF,
        "Road_Network_Report.csv": pd.DataFrame(
            [
                {
                    "From": u,
                    "To": v,
                    "Road Type": data.get("road_type", "arterial"),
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
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for fname, df in files.items():
            archive.writestr(fname, df.to_csv(index=False))
    buf.seek(0)
    return buf.getvalue()


def execute_route_calculation(
    source,
    destination,
    waypoints,
    algorithm,
    strategy,
    custom_weights,
    vehicle,
    drive_mode,
    road_pref,
    max_congestion_pct,
    max_risk_pct,
    weather,
    hour_override,
    departure_offset_mins,
    incident_prob,
    traffic_mult,
    block_incidents,
    low_quality,
    closed_roads,
):
    G = st.session_state.rf_graph
    update_network(
        G,
        weather=weather,
        incident_probability=incident_prob,
        hour_override=hour_override,
        traffic_multiplier=traffic_mult,
    )
    apply_manual_closures(G, closed_roads)
    updated_at = now_ist()

    H = active_graph(
        G,
        strategy,
        block_incidents,
        low_quality,
        custom_weights=custom_weights,
        road_pref=road_pref,
        drive_mode=drive_mode,
        max_congestion_pct=max_congestion_pct,
        max_risk_pct=max_risk_pct,
    )

    stops = (
        [source]
        + [w for w in (waypoints or []) if w != destination]
        + ([destination] if destination else [])
    )
    alt_paths = []
    if len(stops) > 2:
        ordered_stops, path, H = optimize_multi_stop(
            G,
            stops,
            algorithm,
            strategy,
            vehicle,
            block_incidents,
            low_quality,
            custom_weights=custom_weights,
            road_pref=road_pref,
            drive_mode=drive_mode,
            max_congestion_pct=max_congestion_pct,
            max_risk_pct=max_risk_pct,
        )
        route_label = " ➔ ".join(ordered_stops)
    else:
        path, H = find_route(
            G,
            source,
            destination,
            algorithm,
            strategy,
            block_incidents,
            low_quality,
            H=H,
            custom_weights=custom_weights,
            road_pref=road_pref,
            drive_mode=drive_mode,
            max_congestion_pct=max_congestion_pct,
            max_risk_pct=max_risk_pct,
        )
        route_label = f"{source} → {destination}"
        k_paths = find_k_shortest_paths(H, source, destination, k=3)
        alt_paths = [p for p in k_paths if p != path][:2]

    metrics = route_metrics(
        path,
        H,
        vehicle,
        drive_mode=drive_mode,
        departure_offset_mins=departure_offset_mins,
    )
    steps_df = step_breakdown_df(path, H, vehicle)
    road_coords, snapped_osrm = fetch_osrm_road_geometry(path, vehicle)
    gmap_url = build_google_maps_link(path, vehicle)

    st.session_state.rf_active_path = path
    st.session_state.rf_alt_paths = alt_paths
    st.session_state.rf_road_coords = road_coords
    st.session_state.rf_metrics = metrics
    st.session_state.rf_steps_df = steps_df
    st.session_state.rf_status = f"✅ Route calculated at {updated_at} • ETA {metrics['eta_str']}"

    geom_badge = "Snapped to real roads (OSRM)" if snapped_osrm else "Hub-to-hub track"
    st.session_state.rf_report = (
        f"**Visited Sequence:** {route_label}  •  **Arrival ETA:** `{metrics['eta_str']}`  •  *{geom_badge}*\n\n"
        f"**Full Node Path:** {' → '.join(path)}\n\n"
        f"**Active Parameters:** Strategy=`{strategy}` | Vehicle=`{vehicle}` | Mode=`{drive_mode}` | "
        f"RoadPref=`{road_pref}` | MaxCong=`{max_congestion_pct}%` | MaxRisk=`{max_risk_pct}%`\n\n"
        + (f"[🌐 Open This Route in Google Maps]({gmap_url})" if gmap_url else "")
    )

    st.session_state.rf_history.append(
        {
            "Time": updated_at,
            "Route": route_label,
            "ETA": metrics["eta_str"],
            "Algorithm": algorithm,
            "Strategy": strategy,
            "Vehicle": vehicle,
            "Drive Mode": drive_mode,
            "Distance (km)": metrics["distance"],
            "Time (minutes)": metrics["time"],
            "Congestion (%)": metrics["congestion"],
            "Risk (%)": metrics["risk"],
            "Est. Fuel (L)": metrics["fuel_l"],
            "Est. EV (kWh)": metrics["energy_kwh"],
        }
    )

    comp_rows = []
    for method in ["Fastest", "Shortest", "Safest", "Balanced", "Custom Weights"]:
        try:
            p, g_sub = find_route(
                G,
                source,
                destination,
                "Dijkstra",
                method,
                block_incidents,
                low_quality,
                H=H,
                custom_weights=custom_weights,
                road_pref=road_pref,
                drive_mode=drive_mode,
                max_congestion_pct=max_congestion_pct,
                max_risk_pct=max_risk_pct,
            )
            m = route_metrics(
                p,
                g_sub,
                vehicle,
                drive_mode=drive_mode,
                departure_offset_mins=departure_offset_mins,
            )
            comp_rows.append(
                {
                    "Strategy": method,
                    "Distance (km)": m["distance"],
                    "Time (minutes)": m["time"],
                    "ETA": m["eta_str"],
                    "Congestion (%)": m["congestion"],
                    "Risk (%)": m["risk"],
                    "Est. Fuel (L)": m["fuel_l"],
                    "Est. EV (kWh)": m["energy_kwh"],
                }
            )
        except ValueError:
            continue
    st.session_state.rf_comp_df = pd.DataFrame(comp_rows)


# ============================================================
# STREAMLIT UI
# ============================================================

init_session_state()
corrected_count = int((DISTANCE_AUDIT_DF["Status"] == "Corrected").sum())
hour_choices = ["Live Clock"] + [str(h) for h in range(24)]

st.title("🧭 Smart Route Finder 9.0 — Durgapur & Beyond (Streamlit)")
st.caption(
    f"{len(NODES)} Hubs (Durgapur + Outside Durgapur) • {len(ROADS)} Road Links "
    f"({corrected_count} distances auto-corrected) • AI Test R²: {MODEL_R2:.3f} (MAE: {MODEL_MAE:.3f}) • Zero API Keys"
)

with st.sidebar:
    st.header("1. Origin, Stops & Algorithm")
    source = st.selectbox("Source", SORTED_LOCATIONS, index=SORTED_LOCATIONS.index("Benachity"))
    destination = st.selectbox("Destination", SORTED_LOCATIONS, index=SORTED_LOCATIONS.index("Asansol"))
    waypoints = st.multiselect("Optional Intermediate Stops", SORTED_LOCATIONS, default=[])
    algorithm = st.radio("Algorithm", ["Dijkstra", "A*"], index=1, horizontal=True)
    strategy = st.selectbox(
        "Optimization Strategy",
        ["Balanced", "Fastest", "Shortest", "Safest", "Custom Weights"],
        index=0,
    )

    with st.expander("Custom Priority Weights", expanded=False):
        w_time = st.slider("Time Weight", 0.0, 4.0, 1.0, 0.1)
        w_dist = st.slider("Distance Weight", 0.0, 4.0, 1.0, 0.1)
        w_cong = st.slider("Congestion Weight", 0.0, 4.0, 1.3, 0.1)
        w_risk = st.slider("Safety Risk Weight", 0.0, 4.0, 1.1, 0.1)

    st.header("2. Vehicle, Road & Thresholds")
    vehicle = st.selectbox("Vehicle / Travel Mode", list(VEHICLES.keys()), index=0)
    drive_mode = st.selectbox("Drive / Energy Mode", ["Standard", "Fuel Saver", "Eco / EV"], index=0)
    road_pref = st.selectbox(
        "Road Class Preference", ["Any Road", "Prefer Arterial/NH", "Prefer Local"], index=0
    )
    max_congestion_pct = st.slider("Max Allowed Congestion (%)", 20, 100, 100, 5)
    max_risk_pct = st.slider("Max Allowed Risk (%)", 10, 100, 100, 5)

    st.header("3. Departure, Environment & Closures")
    weather = st.selectbox("Weather", ["Clear", "Cloudy", "Rain", "Heavy Rain"], index=0)
    hour_override = st.selectbox("Hour of Day (Peak: 8–10, 17–20)", hour_choices, index=0)
    departure_offset_mins = st.slider("Depart In (minutes)", 0, 720, 0, 15)
    incident_prob = st.slider("Incident Probability (%)", 0, 50, 5, 1)
    traffic_mult = st.slider("Traffic Surge Multiplier", 0.5, 2.0, 1.0, 0.1)
    block_incidents = st.checkbox("Block incident roads", value=False)
    low_quality = st.checkbox("Low quality data mode", value=False)
    closed_roads = st.multiselect("Manual Road Closures", ROAD_CHOICES, default=[])

    calc_clicked = st.button("🚀 Calculate Best Route", type="primary", use_container_width=True)
    refresh_clicked = st.button("📡 Refresh IoT Sensors", use_container_width=True)

custom_weights = {
    "time": w_time,
    "distance": w_dist,
    "congestion": w_cong,
    "risk": w_risk,
}

if refresh_clicked:
    update_network(
        st.session_state.rf_graph,
        weather=weather,
        incident_probability=incident_prob,
        hour_override=hour_override,
        traffic_multiplier=traffic_mult,
    )
    apply_manual_closures(st.session_state.rf_graph, closed_roads)
    st.session_state.rf_status = f"📡 IoT sensors refreshed at {now_ist()}"

if calc_clicked:
    try:
        execute_route_calculation(
            source=source,
            destination=destination,
            waypoints=waypoints,
            algorithm=algorithm,
            strategy=strategy,
            custom_weights=custom_weights,
            vehicle=vehicle,
            drive_mode=drive_mode,
            road_pref=road_pref,
            max_congestion_pct=max_congestion_pct,
            max_risk_pct=max_risk_pct,
            weather=weather,
            hour_override=hour_override,
            departure_offset_mins=departure_offset_mins,
            incident_prob=incident_prob,
            traffic_mult=traffic_mult,
            block_incidents=block_incidents,
            low_quality=low_quality,
            closed_roads=closed_roads,
        )
    except Exception as exc:
        st.session_state.rf_status = f"⚠️ {exc}"
        st.error(str(exc))

st.info(st.session_state.rf_status)

m = st.session_state.rf_metrics
k1, k2, k3, k4, k5 = st.columns(5)
k1.metric("Distance", f"{m['distance']} km" if m else "—")
k2.metric("Duration & ETA", f"{m['time']} min ({m['eta_str']})" if m else "—")
k3.metric("Avg. Congestion", f"{m['congestion']}%" if m else "—")
k4.metric("Avg. Risk", f"{m['risk']}%" if m else "—")
k5.metric("Est. Fuel / EV", f"{m['fuel_l']} L / {m['energy_kwh']} kWh" if m else "—")

st.markdown(st.session_state.rf_report)

H_curr = active_graph(
    st.session_state.rf_graph,
    strategy,
    block_incidents,
    low_quality,
    custom_weights=custom_weights,
    road_pref=road_pref,
    drive_mode=drive_mode,
    max_congestion_pct=max_congestion_pct,
    max_risk_pct=max_risk_pct,
)

tab_map, tab_steps, tab_analytics, tab_iot, tab_audit, tab_export = st.tabs(
    [
        "🗺️ Route & Twin Map",
        "🛣️ Turn-by-Turn Directions",
        "📊 Analytics",
        "📡 IoT Sensors",
        "📏 Distance Audit",
        "📁 Export",
    ]
)

with tab_map:
    map_mode = st.radio(
        "Map View", ["Geographic Map", "Schematic Network"], index=0, horizontal=True
    )
    fig_map = draw_map(
        st.session_state.rf_graph,
        H_curr,
        st.session_state.rf_active_path,
        road_coords=st.session_state.rf_road_coords,
        alt_paths=st.session_state.rf_alt_paths,
        map_mode=map_mode,
    )
    st.plotly_chart(fig_map, use_container_width=True)

    st.subheader("Strategy & Alternative Comparison (Origin → Destination)")
    if not st.session_state.rf_comp_df.empty:
        st.dataframe(st.session_state.rf_comp_df, use_container_width=True, hide_index=True)
    else:
        st.caption("Calculate a route to compare strategies.")

with tab_steps:
    if not st.session_state.rf_steps_df.empty:
        st.dataframe(st.session_state.rf_steps_df, use_container_width=True, hide_index=True)
    else:
        st.caption("No turn-by-turn steps yet. Click **Calculate Best Route**.")

with tab_analytics:
    fig_cong, fig_veh, hist_df = build_analytics_charts(
        st.session_state.rf_graph, st.session_state.rf_history
    )
    c1, c2 = st.columns(2)
    c1.plotly_chart(fig_cong, use_container_width=True)
    c2.plotly_chart(fig_veh, use_container_width=True)
    st.subheader("Session Route History")
    if not hist_df.empty:
        st.dataframe(hist_df, use_container_width=True, hide_index=True)
    else:
        st.caption("No routes calculated in this session yet.")

with tab_iot:
    st.dataframe(sensor_dataframe(st.session_state.rf_graph), use_container_width=True, hide_index=True)

with tab_audit:
    st.dataframe(DISTANCE_AUDIT_DF, use_container_width=True, hide_index=True)

with tab_export:
    zip_bytes = build_zip_bytes(st.session_state.rf_graph, st.session_state.rf_history)
    st.download_button(
        label="⬇️ Download Smart_Route_Finder_Reports.zip",
        data=zip_bytes,
        file_name="Smart_Route_Finder_Reports.zip",
        mime="application/zip",
    )
