import pickle
import json
import pandas as pd
import streamlit as st
from pathlib import Path
from .constants import GRAPH_DIR


@st.cache_data(show_spinner=False)
def load_graph_index() -> pd.DataFrame:
    """Load all graph stats JSON files into a single DataFrame."""
    records = []
    for sf in sorted(GRAPH_DIR.glob("*_stats.json")):
        try:
            stats = json.loads(sf.read_text())
            stats["pickle_path"] = str(sf).replace("_stats.json", ".gpickle")
            stats["filename"]    = sf.stem.replace("_stats", "")
            records.append(stats)
        except Exception:
            pass
    df = pd.DataFrame(records)
    df["label_name"] = df["label"].map({0: "Benign", 1: "Attack"})
    df["timestamp"]  = pd.to_datetime(df["timestamp"])
    return df


# Not cached — caller should manage caching if needed
def load_graph(pickle_path: str):
    with open(pickle_path, "rb") as f:
        return pickle.load(f)


def get_random_row(df: pd.DataFrame, label: int | None = None):
    """Return a random row (optionally filtered by label)."""
    subset = df if label is None else df[df["label"] == label]
    return subset.sample(1).iloc[0]


def get_graph_pair(df: pd.DataFrame):
    """Return (benign_row, benign_G), (attack_row, attack_G) — one each."""
    b_row = get_random_row(df, label=0)
    a_row = get_random_row(df, label=1)
    return (b_row, load_graph(b_row["pickle_path"])), \
           (a_row, load_graph(a_row["pickle_path"]))
