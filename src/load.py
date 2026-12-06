"""loads statsbomb open data. cached in data/raw so each match only downloads once"""

import os
import json
import warnings
from pathlib import Path

import pandas as pd
from statsbombpy import sb

RAW = "../data/raw"

# these columns say what happened after the event, so they leak the answer
LEAKS = [
    "shot_outcome",
    "shot_statsbomb_xg",
    "shot_end_location",
    "shot_deflected",
    "out",
    "shot_saved_to_post",
    "shot_saved_off_target",
    "pass_outcome",
    "pass_recipient",
    "pass_goal_assist",
    "pass_shot_assist",
    "pass_assisted_shot_id",
    "pass_recipient_id",
    "pass_deflected",
]

# statsbombpy warns about no login on every call, open data doesnt need one
warnings.filterwarnings("ignore", category=UserWarning, module="statsbombpy")

os.makedirs(f"{RAW}/events", exist_ok=True)
os.makedirs(f"{RAW}/frames", exist_ok=True)
os.makedirs(f"{RAW}/lineups", exist_ok=True)

def loadMatches():
    """all matches, with gender and if 360 data exists"""
    path = f"{RAW}/matches.pkl"
    if os.path.exists(path):
        return pd.read_pickle(path)

    competitions = sb.competitions()
    tables = []
    for index, row in competitions.iterrows():
        table = sb.matches(competition_id=row["competition_id"], season_id=row["season_id"])
        # gender is on the competition, not the match
        table["gender"] = row["competition_gender"]
        tables.append(table)
    
    matches = pd.concat(tables, ignore_index=True)
    matches["has360"] = matches["match_status_360"] == "available"
    matches.to_pickle(path)
    return matches

def loadEvents(matchId):
    """events of one match"""
    path = f"{RAW}/events/{matchId}.pkl.gz"
    if os.path.exists(path):
        return pd.read_pickle(path)

    events = sb.events(match_id=matchId)
    events.to_pickle(path)
    return events

def loadFrames(matchId):
    """360 frames of one match"""
    path = f"{RAW}/frames/{matchId}.pkl.gz"
    if os.path.exists(path):
        return pd.read_pickle(path)

    frames = sb.frames(match_id=matchId)
    frames.to_pickle(path)
    return frames

def loadLineups(matchId):
    """Lineups of one match, with nicknames and the minutes each player was on the pitch."""
    path = f"{RAW}/lineups/{matchId}.pkl.gz"
    if os.path.exists(path):
        return pd.read_pickle(path)

    lineups = sb.lineups(match_id=matchId)
    pd.to_pickle(lineups, path)
    return lineups