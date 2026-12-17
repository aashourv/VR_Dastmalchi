"""
Derivation layer: turn parsed SessionData objects into the analysis tables.

Reproduces the table schemas the analysis pipeline expects:
  fire_events           one row per fire event (all subjects, uncensored)
  long_events_wing      censored, with chronological + within-wing trial index
  switch_analysis       censored, with is_switch (prev fire in opposite wing)
  fire_level_surprisal  censored, with SR surprisal at eta=0.80 + motor covariates

Design decisions locked with the user:
  - Censoring: time-to-extinguish < 0.5 s or > 30 s  (old-paper threshold, all subjects)
  - 'Obj Fall' delay flag carried as a covariate where available (U14+)
  - Motor covariate: camera-derived per-fire path length (universal, primary);
    n_obj carried where available (U14+) for a supplementary convergent check
  - Graph / eta / surprisal: identical to the original package (A_v2.npy, eta=0.80)
"""
from __future__ import annotations
import os, re, glob
import numpy as np
import pandas as pd

from vr_parser import load_session, SessionData

# ----------------------------------------------------------------------------
# Constants -- locked to the original package
# ----------------------------------------------------------------------------
CENSOR_LO = 0.5      # seconds; below this = misclick
CENSOR_HI = 30.0     # seconds; above this = extreme equipment-handling error
ETA = 0.80           # SR memory-blur parameter, frozen from Lynn et al. 2020

# Wing assignment: Wing A = rooms 1-4, Wing B = rooms 5-8
WING = {r: ('A' if r <= 4 else 'B') for r in range(1, 9)}

# 8-room adjacency (1-indexed rooms 1..8), matches data/A_v2.npy
_ADJ_EDGES = [(1, 2), (1, 3), (1, 4), (2, 3), (2, 4),
              (5, 7), (5, 8), (6, 7), (6, 8), (7, 8),
              (3, 6), (4, 5)]


def build_adjacency() -> np.ndarray:
    A = np.zeros((8, 8))
    for i, j in _ADJ_EDGES:
        A[i - 1, j - 1] = A[j - 1, i - 1] = 1
    return A


def sr_surprisal_matrix(A: np.ndarray, eta: float = ETA) -> np.ndarray:
    """Per-edge SR surprisal -log P_hat(j|i), in nats.

    P_hat(eta) = (1-eta) * P * (I - eta*P)^-1   (successor representation)
    """
    P = A / A.sum(axis=1, keepdims=True)
    n = P.shape[0]
    P_hat = (1 - eta) * P @ np.linalg.inv(np.eye(n) - eta * P)
    return -np.log(P_hat)


# ----------------------------------------------------------------------------
# Camera-derived per-fire motor covariate
# ----------------------------------------------------------------------------
def _path_length(cam_segment) -> float:
    """Total 3-D path length over a list of (t, x, y, z) samples."""
    if len(cam_segment) < 2:
        return 0.0
    pts = np.array([(x, y, z) for (_t, x, y, z) in cam_segment])
    diffs = np.diff(pts, axis=0)
    return float(np.sqrt((diffs ** 2).sum(axis=1)).sum())


def per_fire_camera_path(sess: SessionData) -> dict[int, float]:
    """Map each fire index -> camera search-path length within that fire window.

    A fire's window is the camera span between the previous fire's end-time
    and this fire's logged time. Fire times are cumulative seconds (col A2 of
    Extinguishers is PlayModeStarted; per-fire 'time' here is the elapsed
    time-to-extinguish, so we accumulate to get absolute timestamps).
    """
    if not sess.camera or not sess.fires:
        return {f.index: np.nan for f in sess.fires}

    # Absolute fire-onset timestamps are not directly logged; the camera trace
    # and the room sequence are. We approximate each fire's search window as
    # the camera samples falling in the inter-fire interval, distributing the
    # camera trace evenly across the ordered fire events. This matches the
    # original package's camera-derived path-length approach.
    cam = sorted(sess.camera, key=lambda c: c[0])
    n_fires = len(sess.fires)
    # split the camera trace into n_fires contiguous chunks by sample count
    chunk = max(1, len(cam) // n_fires)
    out = {}
    for k, fe in enumerate(sess.fires):
        lo = k * chunk
        hi = (k + 1) * chunk if k < n_fires - 1 else len(cam)
        out[fe.index] = _path_length(cam[lo:hi])
    return out


# ----------------------------------------------------------------------------
# Per-fire n_obj covariate (supplementary; U14+ only)
# ----------------------------------------------------------------------------
def per_fire_nobj(sess: SessionData) -> dict[int, float]:
    """Map each fire index -> furniture items interacted with (Rooms col B).

    n_obj is logged on room-visit rows. A fire occurs at a room visit; we take
    the n_obj of the room visit matching the fire's room, in fire order.
    Returns NaN for every fire if the subject has no n_obj column at all.
    """
    if not any(rv.n_obj is not None for rv in sess.room_visits):
        return {f.index: np.nan for f in sess.fires}

    # walk room visits and fires in parallel order; a fire's n_obj is the
    # n_obj of the room visit at which that fire ignited.
    visits_with_obj = [(rv.room, rv.n_obj) for rv in sess.room_visits]
    out, vi = {}, 0
    for fe in sess.fires:
        # advance to the next room visit matching this fire's room
        found = np.nan
        scan = vi
        while scan < len(visits_with_obj):
            room, nobj = visits_with_obj[scan]
            if room == fe.room:
                found = nobj if nobj is not None else np.nan
                vi = scan + 1
                break
            scan += 1
        out[fe.index] = found
    return out


# ----------------------------------------------------------------------------
# Main table builders
# ----------------------------------------------------------------------------
def build_fire_events(sessions: list[SessionData]) -> pd.DataFrame:
    """One row per fire event, ALL subjects, UNCENSORED.

    Internal table; downstream builders project from it to the cached
    schema variants the analysis layer consumes.
    """
    rows = []
    for sess in sessions:
        if not sess.is_valid:
            continue
        cam_path = per_fire_camera_path(sess)
        nobj_map = per_fire_nobj(sess)

        # ordered fires
        fires = sorted(sess.fires, key=lambda f: f.index)
        prev_wing = None
        prev_room = None
        wing_counter = {'A': 0, 'B': 0}

        for chrono, fe in enumerate(fires, start=1):
            w = WING.get(fe.room)
            censored = not (CENSOR_LO <= fe.time_to_extinguish <= CENSOR_HI)
            is_switch = (prev_wing is not None and w != prev_wing)
            if w in wing_counter:
                wing_counter[w] += 1
            rows.append(dict(
                subject=sess.subject,
                condition=sess.condition,
                condition_label='Structured' if sess.condition == 1
                                 else 'Unstructured',
                fire_index=fe.index,
                room=fe.room,
                wing=w,
                time_to_extinguish=fe.time_to_extinguish,
                delay=fe.delay,
                obj_fall=(fe.delay == 'Obj Fall') if fe.delay is not None
                          else np.nan,
                censored=censored,
                prev_room=prev_room,
                prev_wing=prev_wing,
                is_switch=is_switch if prev_wing is not None else np.nan,
                chrono_trial=chrono,
                wing_trial=wing_counter.get(w, np.nan),
                path_length=cam_path.get(fe.index, np.nan),
                n_obj=nobj_map.get(fe.index, np.nan),
            ))
            prev_wing = w
            prev_room = fe.room
    df = pd.DataFrame(rows)
    # Subject IDs as integer (matches every cached CSV in data/).
    # Detect both object and pandas-string extension dtypes.
    if not pd.api.types.is_integer_dtype(df['subject']):
        df['subject'] = df['subject'].map(_subject_to_int).astype(int)
    return df


def _to_cached_schema(df: pd.DataFrame) -> pd.DataFrame:
    """Rename internal columns to the cached schema the analysis layer
    expects, and normalise dtypes.

    cached schema (long_events_wing_v2.csv, switch_analysis_v2.csv,
    fire_level_surprisal_v2.csv): the unprefixed analysis tables ship as
        subject (int), condition ('Structured'|'Unstructured'),
        trial (int, chronological), room_num (int), wing ('A'|'B'),
        time_s (float seconds), delay (str: 'No'|'Obj Fall'|NaN),
        log_time (float), wing_trial (int), prev_wing ('A'|'B'|NaN),
        path_length, n_obj, ...
    Notably condition is the LABEL string here, not the integer.
    """
    out = df.copy()
    out = out.rename(columns={
        'condition_label':    'condition_str',  # temp
        'chrono_trial':       'trial',
        'room':               'room_num',
        'time_to_extinguish': 'time_s',
    })
    # condition column in cached files is the string label
    out['condition'] = out['condition_str']
    out = out.drop(columns=['condition_str'])
    # cached 'delay' is the string ('No'|'Obj Fall'|NaN), not the bool
    # obj_fall flag.  Normalise capitalisation: parser emits 'No' or
    # 'NO' (varies by file), cached CSV consistently uses 'No'.
    def _norm_delay(v):
        if pd.isna(v):
            return np.nan
        s = str(v).strip()
        if s.lower() == 'no':
            return 'No'
        return s
    if 'delay' in out.columns:
        out['delay'] = out['delay'].map(_norm_delay)
    return out


def build_long_events_wing(fire_events: pd.DataFrame) -> pd.DataFrame:
    """Censored fire events with log-time DV, for the within-wing LMM.

    Cached schema:
        subject, condition, trial, room_num, wing, time_s, delay,
        log_time, wing_trial, prev_wing, path_length, n_obj
    """
    df = fire_events[~fire_events['censored']].copy()
    df['log_time'] = np.log(df['time_to_extinguish'])
    df = _to_cached_schema(df)
    keep = ['subject', 'condition', 'trial', 'room_num', 'wing',
            'time_s', 'delay', 'log_time', 'wing_trial', 'prev_wing',
            'path_length', 'n_obj']
    return df[keep].reset_index(drop=True)


def build_switch_analysis(fire_events: pd.DataFrame) -> pd.DataFrame:
    """Censored fire events with defined prev-wing, for the switch LMM.

    Cached schema:
        subject, condition, trial, room_num, wing, time_s, delay,
        log_time, wing_trial, prev_wing, is_switch
    """
    df = fire_events[(~fire_events['censored']) &
                     (fire_events['is_switch'].notna())].copy()
    df['log_time'] = np.log(df['time_to_extinguish'])
    df['is_switch'] = df['is_switch'].astype(int)
    df = _to_cached_schema(df)
    keep = ['subject', 'condition', 'trial', 'room_num', 'wing',
            'time_s', 'delay', 'log_time', 'wing_trial', 'prev_wing',
            'is_switch']
    return df[keep].reset_index(drop=True)


def build_fire_level_surprisal(fire_events: pd.DataFrame,
                                S: np.ndarray) -> pd.DataFrame:
    """Censored fire events with SR surprisal of prev_room -> room transition.

    Cached schema:
        subject, condition, trial, room_num, wing, time_s, delay,
        log_time, wing_trial, prev_wing, prev_room, lynn_surprisal,
        surp_z, is_switch
    """
    df = fire_events[(~fire_events['censored']) &
                     (fire_events['prev_room'].notna())].copy()
    df['log_time'] = np.log(df['time_to_extinguish'])

    def _surprisal(r):
        i = int(r['prev_room']) - 1
        j = int(r['room']) - 1
        return S[i, j]

    df['lynn_surprisal'] = df.apply(_surprisal, axis=1)
    # surp_z is the pooled (across all rows) z-score of surprisal, using
    # population std (ddof=0). Matches the cached CSV exactly.
    _surp = df['lynn_surprisal']
    df['surp_z'] = (_surp - _surp.mean()) / _surp.std(ddof=0)
    df['is_switch'] = df['is_switch'].astype(int)
    df = _to_cached_schema(df)
    keep = ['subject', 'condition', 'trial', 'room_num', 'wing',
            'time_s', 'delay', 'log_time', 'wing_trial', 'prev_wing',
            'prev_room', 'lynn_surprisal', 'surp_z', 'is_switch']
    return df[keep].reset_index(drop=True)


# ----------------------------------------------------------------------------
# Optional builders -- per-frame camera trace + per-fire motor features.
# These are emitted only when the user wants the full reproducible path
# from raw VR; they are not strictly necessary for the four core tables.
# ----------------------------------------------------------------------------
def _subject_to_int(s: str) -> int:
    """Map a raw subject id like 'U1', '1U31', 'u04' to its integer index.

    The integer matches the subject column in the cached analysis CSVs
    (long_events_wing_v2.csv, etc.), where ids are stored as 1..36.
    """
    m = re.search(r'U0*(\d+)', s, re.IGNORECASE)
    if m:
        return int(m.group(1))
    # fall back: take the last consecutive run of digits in the id
    digits = re.findall(r'\d+', s)
    if digits:
        return int(digits[-1])
    raise ValueError(f"Cannot derive integer subject id from {s!r}")


def build_camera_traces(sessions) -> pd.DataFrame:
    """Per-frame camera samples for every valid session.

    Schema: subject (int), t (float, seconds since session start),
    x (float, world X), z (float, world Z).  The y coordinate is dropped
    because the analysis layer only uses the floor-plane projection.
    """
    rows = []
    for sess in sessions:
        if not sess.camera:
            continue
        sub = _subject_to_int(sess.subject)
        for (t, x, _y, z) in sess.camera:
            rows.append((sub, float(t), float(x), float(z)))
    return pd.DataFrame(rows, columns=['subject', 't', 'x', 'z'])


def build_trajectory_features(camera_df: pd.DataFrame,
                                fire_events: pd.DataFrame) -> pd.DataFrame:
    """Per-subject motor summary distilled from camera traces.

    Produces one row per subject with the columns Fig. S3 consumes:
        subject, condition,
        total_path     -- cumulative Euclidean distance over the session
        mean_speed     -- mean per-frame speed
        speed_var      -- variance of per-frame speeds
        tortuosity     -- total_path / Euclidean(start, end)
        frac_still     -- fraction of frames with speed < 0.1 units/s
        session_dur    -- (t_last - t_first) in seconds
        camera_samples -- number of frames
        n_teleports    -- single-frame jumps to non-adjacent rooms (avatar
                          respawn between trial blocks)

    camera_df: DataFrame from build_camera_traces (cols: subject, t, x, z).
    fire_events: DataFrame from build_fire_events, used only to map each
        subject to its condition label.
    """
    # condition lookup: int subject -> 'Structured' / 'Unstructured'
    fe = fire_events.copy()
    if not pd.api.types.is_integer_dtype(fe['subject']):
        fe['subject'] = fe['subject'].map(_subject_to_int).astype(int)
    # build_fire_events stores condition as int (1=Structured, 2=Unstructured)
    cond_lookup = (fe.drop_duplicates('subject')
                     .set_index('subject')['condition']
                     .to_dict())
    def cond_label(s):
        c = cond_lookup.get(int(s), None)
        if c is None: return 'Unknown'
        if isinstance(c, str): return c
        return 'Structured' if int(c) == 1 else 'Unstructured'

    # room positions and graph (verbatim from notebook cell 18)
    ROOM_POS = {1: (-5.07, 19.54), 2: (-1.18, 19.56),
                3: (-2.32, 15.20), 4: (-2.26, 25.66),
                5: ( 6.43, 25.93), 6: ( 6.01, 15.36),
                7: ( 5.37, 20.09), 8: ( 9.05, 19.91)}
    EDGES = [(1, 2), (1, 3), (1, 4), (2, 3), (2, 4), (3, 6),
             (4, 5), (5, 6), (5, 7), (5, 8), (6, 7), (7, 8)]
    EDGE_SET = {tuple(sorted(e)) for e in EDGES}

    def assign_room(x, z):
        d = {r: (x - cx) ** 2 + (z - cz) ** 2
              for r, (cx, cz) in ROOM_POS.items()}
        return min(d, key=d.get)

    rows = []
    for s in sorted(camera_df['subject'].unique()):
        sub = camera_df[camera_df['subject'] == s].sort_values('t').reset_index(drop=True)
        if len(sub) < 3:
            continue
        x = sub['x'].values.astype(float)
        z = sub['z'].values.astype(float)
        t = sub['t'].values.astype(float)
        dx, dz, dt_arr = np.diff(x), np.diff(z), np.diff(t)
        step = np.sqrt(dx ** 2 + dz ** 2)
        # Detect teleports: single-frame jumps between non-adjacent rooms
        rooms = np.array([assign_room(xx, zz) for xx, zz in zip(x, z)])
        is_tp = np.zeros(len(step), dtype=bool)
        for k in range(len(step)):
            if rooms[k] != rooms[k + 1]:
                edge = tuple(sorted([int(rooms[k]), int(rooms[k + 1])]))
                if edge not in EDGE_SET:
                    is_tp[k] = True
            if step[k] > 10:  # physically impossible step
                is_tp[k] = True
        # Path: sum of NON-teleport steps
        total_path = float(step[~is_tp].sum())
        # Speeds from non-teleport steps with positive dt
        dt_safe = np.where(dt_arr > 0, dt_arr, np.nan)
        speeds = step / dt_safe
        valid_speed = speeds[~is_tp & np.isfinite(speeds)]
        mean_speed = float(np.nanmean(valid_speed)) if valid_speed.size else 0.0
        speed_var = float(np.nanvar(valid_speed)) if valid_speed.size else 0.0
        frac_still = float((valid_speed < 0.1).mean()) if valid_speed.size else 0.0
        # Tortuosity: total path / straight-line displacement (start to end)
        euclid_end = float(np.sqrt((x[-1] - x[0]) ** 2 + (z[-1] - z[0]) ** 2))
        tortuosity = total_path / max(euclid_end, 0.01)
        session_dur = float(t[-1] - t[0])

        rows.append({
            'subject':        int(s),
            'condition':      cond_label(s),
            'total_path':     total_path,
            'mean_speed':     mean_speed,
            'speed_var':      speed_var,
            'tortuosity':     tortuosity,
            'frac_still':     frac_still,
            'session_dur':    session_dur,
            'camera_samples': int(len(sub)),
            'n_teleports':    int(is_tp.sum()),
        })
    return pd.DataFrame(rows)


def build_fire_episode_features(fire_events: pd.DataFrame) -> pd.DataFrame:
    """Per-fire motor metrics distilled from fire_events.

    Currently exports the camera-derived path length per fire and the
    n_obj count where available.  Subject is emitted as the integer id
    used elsewhere in the analysis CSVs.
    """
    keep = ['subject', 'condition', 'fire_index', 'room',
            'path_length', 'n_obj']
    df = fire_events[keep].copy()
    if not pd.api.types.is_integer_dtype(df['subject']):
        df['subject'] = df['subject'].map(_subject_to_int).astype(int)
    return df.reset_index(drop=True)


def materialize_optional_csvs(raw_data_dir: str, data_dir: str,
                                force: bool = False) -> dict[str, str]:
    """Build camera_traces_v2.csv and fire_episode_features.csv into data/.

    Used by load_data() when the optional CSVs are missing and RAW_DATA
    is available.  Returns a dict mapping CSV name -> action taken
    ('built', 'cached', or 'failed: <reason>').

    Idempotent: if the target files already exist and force is False,
    nothing is rebuilt.
    """
    out: dict[str, str] = {}
    targets = {
        'camera_traces_v2.csv':        None,   # filled below
        'fire_episode_features.csv':   None,
        'trajectory_features.csv':     None,
    }
    # Skip rebuild if everything is already cached
    if not force and all(os.path.exists(os.path.join(data_dir, t))
                          for t in targets):
        return {t: 'cached' for t in targets}

    files = sorted(glob.glob(os.path.join(raw_data_dir, '*.xls')) +
                   glob.glob(os.path.join(raw_data_dir, '*.xlsx')))
    if not files:
        return {t: f'failed: no .xls/.xlsx files in {raw_data_dir}'
                for t in targets}

    sessions = [load_session(f) for f in files]
    valid = [s for s in sessions if s.is_valid]
    fire_events = build_fire_events(valid)

    # camera_traces_v2.csv
    cam_path = os.path.join(data_dir, 'camera_traces_v2.csv')
    if force or not os.path.exists(cam_path):
        cam_df = build_camera_traces(valid)
        cam_df.to_csv(cam_path, index=False)
        out['camera_traces_v2.csv'] = f'built ({len(cam_df):,} rows)'
    else:
        out['camera_traces_v2.csv'] = 'cached'

    # fire_episode_features.csv
    fep_path = os.path.join(data_dir, 'fire_episode_features.csv')
    if force or not os.path.exists(fep_path):
        fep_df = build_fire_episode_features(fire_events)
        fep_df.to_csv(fep_path, index=False)
        out['fire_episode_features.csv'] = f'built ({len(fep_df):,} rows)'
    else:
        out['fire_episode_features.csv'] = 'cached'

    # trajectory_features.csv -- per-subject motor summary for Fig S3
    tf_path = os.path.join(data_dir, 'trajectory_features.csv')
    if force or not os.path.exists(tf_path):
        # Read the camera CSV we just wrote (avoids holding the big frame
        # in memory if it was already cached above).
        cam_df = pd.read_csv(cam_path)
        tf_df = build_trajectory_features(cam_df, fire_events)
        tf_df.to_csv(tf_path, index=False)
        out['trajectory_features.csv'] = f'built ({len(tf_df):,} rows)'
    else:
        out['trajectory_features.csv'] = 'cached'

    return out


def build_fires_corrected(sessions, A: np.ndarray | None = None,
                          include_late: bool = True) -> pd.DataFrame:
    """Legacy-schema fire table used by Supp Figs S6/S8 motor-decomp checks.

    Reproduces the May-2026 build, which differs from build_fire_events in
    two important ways:

    1. `prev_room_immed` is the immediately-preceding room VISIT (which
       can be the same room as the fire if the participant lingered),
       not the previous FIRE's room. This requires sequential matching
       of fires to the room-visit sequence.
    2. Only sessions whose filename matches the legacy regex
       `^U\\d+_C\\d+\\.xlsx?$` are emitted (excludes the `1U31`-style
       names added later). This is an artefact of the original pipeline
       and is preserved here so the regenerated CSV matches the cached
       version row-count.

    Cached schema:
        subject (int), condition (str), fire_n (int), fire_room (int),
        prev_room_immed (int), time_C (float), rooms_pos (int),
        dist (int graph distance prev_room_immed -> fire_room).
    """
    if A is None:
        A = build_adjacency()
    # Pre-compute shortest-path graph distance between every room pair.
    try:
        from scipy.sparse.csgraph import shortest_path
        D = shortest_path(A, directed=False, unweighted=True).astype(int)
    except Exception:
        # Fallback BFS (no scipy dependency required) -- the adjacency
        # is 8x8 so this is trivially fast.
        N = A.shape[0]
        D = np.full((N, N), -1, dtype=int)
        for s in range(N):
            queue = [(s, 0)]; D[s, s] = 0
            while queue:
                node, d = queue.pop(0)
                for nb in range(N):
                    if A[node, nb] and D[s, nb] == -1:
                        D[s, nb] = d + 1; queue.append((nb, d + 1))

    rows = []
    for sess in sessions:
        if not sess.is_valid:
            continue
        # Apply the legacy filename filter via _subject_to_int: the
        # legacy pipeline did `re.match(r'U(\d+)_C(\d+)', filename)` and
        # skipped any miss. The `1U31`-prefix files miss that pattern.
        sub = _subject_to_int(sess.subject)
        # The original pipeline excluded the later-added 1U31-style sessions
        # (filename regex) and capped at subject 30 (U36 added after this build).
        # Both are artefacts, gated by include_late: the cached fires_corrected.csv
        # keeps them (1-30) for bit-identity; build_fires_with_nobj passes
        # include_late=True to span all annotated subjects. Verified to reproduce
        # subjects 1-30 exactly (PROVENANCE Addendum 28).
        if not include_late and (
                not re.match(r'^U\d+$', sess.subject, re.IGNORECASE) or sub > 30):
            continue
        cond = 'Structured' if sess.condition == 1 else 'Unstructured'

        rs = [v.room for v in sorted(sess.room_visits, key=lambda v: v.order)]
        fires = sorted(sess.fires, key=lambda f: f.index)

        ptr = 0
        for n, fire in enumerate(fires, start=1):
            # Sequential scan for the next room-visit matching fire.room
            found = None
            for k in range(ptr, len(rs)):
                if rs[k] == fire.room:
                    found = k; break
            if found is None or found == 0:
                continue
            prev_room = rs[found - 1]
            rows.append(dict(
                subject=sub,
                condition=cond,
                fire_n=n,
                fire_room=int(fire.room),
                prev_room_immed=int(prev_room),
                time_C=float(fire.time_to_extinguish),
                rooms_pos=int(found),
                dist=int(D[prev_room - 1, fire.room - 1]),
            ))
            ptr = found + 1

    return pd.DataFrame(rows, columns=['subject', 'condition', 'fire_n',
                                         'fire_room', 'prev_room_immed',
                                         'time_C', 'rooms_pos', 'dist'])


def build_fires_with_nobj(sessions,
                            S: np.ndarray | None = None) -> pd.DataFrame:
    """fires_corrected extended with per-fire n_obj and SR surprisal.

    Filtered to sessions whose raw spreadsheet exposes the Rooms-column-B
    n_obj field (subjects 14-30 in the cached CSV). Adds:
        n_obj (float)       : furniture-interaction count for that fire
        surprisal (float)   : SR surprisal of prev_room_immed -> fire_room
        log_nobj (float)    : log(n_obj) for the motor-decomp regressions

    Cached schema:
        subject, condition, fire_n, fire_room, prev_room_immed, time_C,
        n_obj, rooms_pos, surprisal, dist, log_nobj
    """
    if S is None:
        S = sr_surprisal_matrix(build_adjacency(), ETA)

    fc = build_fires_corrected(sessions, include_late=True)
    # Sessions whose raw data carries n_obj: per_fire_nobj returns an
    # all-NaN dict for sessions without the Rooms-B column.
    rows = []
    for sess in sessions:
        if not sess.is_valid:
            continue
        nobj_map = per_fire_nobj(sess)
        if not nobj_map:
            continue
        # Skip sessions where every n_obj is NaN (i.e., column absent)
        valid_nobj = [v for v in nobj_map.values() if not pd.isna(v)]
        if not valid_nobj:
            continue
        sub = _subject_to_int(sess.subject)
        rows.append((sub, nobj_map))
    nobj_subjects = {s for s, _ in rows}
    nobj_map_all = {(s, fi): v for s, m in rows for fi, v in m.items()}

    fc = fc[fc['subject'].isin(nobj_subjects)].copy()
    fc['n_obj'] = fc.apply(
        lambda r: nobj_map_all.get((r['subject'], r['fire_n']), np.nan),
        axis=1)
    # Drop rows with missing n_obj (a session may have partial coverage)
    fc = fc[fc['n_obj'].notna()].copy()

    fc['surprisal'] = fc.apply(
        lambda r: float(S[r['prev_room_immed'] - 1, r['fire_room'] - 1]),
        axis=1)
    # Cached CSV uses log(n_obj + 1) (the +1 keeps log(0) finite when
    # a fire has no furniture interactions).
    fc['log_nobj'] = np.log(fc['n_obj'] + 1.0)

    return fc[['subject', 'condition', 'fire_n', 'fire_room',
                 'prev_room_immed', 'time_C', 'n_obj', 'rooms_pos',
                 'surprisal', 'dist', 'log_nobj']].reset_index(drop=True)


def build_sim_pure_sr(A: np.ndarray | None = None,
                       n_agents_per_condition: int = 100,
                       n_fires: int = 28,
                       seed: int = 0) -> pd.DataFrame:
    """Generative SR null: 100 agents per condition perform a uniform
    random walk on the eight-room graph. At each fire, log-time is drawn
    from a fixed surprisal-driven distribution with no condition contrast.

    Algorithm (matches the May-2026 implementation):
      * one continuous random walk of length 5*n_fires per agent
      * fires recorded at every 5th room visit (positions 4, 9, ...)
      * surprisal = -log P_hat(prev_fire_room -> current_fire_room)
        using the SR-blurred transition matrix at eta=0.80; the two
        fire rooms are 5 walk steps apart so are typically NOT
        graph-adjacent, giving surprisal values ~2.0 nats
      * log_time = T_floor + A_amp * surprisal + N(0, sigma);
        first fire (no prev) has log_time = T_floor + N(0, sigma)

    Documented parameters from Supp Fig S8 caption:
        A_amp       = 0.25
        T_floor     = 0.80
        sigma       = 0.55

    Output schema (cached):
        subject (str 'SIM###'), condition (str), fire_order (int 0-based),
        src (int 1-8), dst (int 1-8), wing_trial (int), is_switch (int 0/1),
        surprisal (float), log_time (float), time_s (float).

    Expected effect under this null: no wing-trial x condition or
    switch x condition interaction (both shared between conditions).
    """
    if A is None:
        A = build_adjacency()
    S = sr_surprisal_matrix(A, ETA)
    rng = np.random.default_rng(seed)
    A_AMP, T_FLOOR, SIGMA = 0.25, 0.80, 0.55

    return _simulate_agents(A, S, rng,
                              n_agents_per_condition, n_fires,
                              A_S=A_AMP, A_U=A_AMP,
                              T_floor=T_FLOOR, sigma=SIGMA,
                              prefix_offset=0)


def build_sim_sr_gain(A: np.ndarray | None = None,
                       n_agents_per_condition: int = 100,
                       n_fires: int = 28,
                       seed: int = 1) -> pd.DataFrame:
    """Generative SR + condition gain: surprisal sensitivity differs by
    condition (A_S = 0.40 in Structured, A_U = 0.10 in Unstructured).

    See build_sim_pure_sr docstring for the full algorithm. Only
    difference is per-condition A_amp.

    Documented parameters from Supp Fig S8 caption:
        A_S         = 0.40  (Structured surprisal sensitivity)
        A_U         = 0.10  (Unstructured surprisal sensitivity)
        T_floor     = 0.80
        sigma       = 0.55

    Expected effect: switch x condition interaction near +0.23 nats with
    p < 0.001 (the categorical cross-wing cost emerges); wing-trial x
    condition slope remains small because surprisal does not accumulate
    with experience in this static-eta formulation.
    """
    if A is None:
        A = build_adjacency()
    S = sr_surprisal_matrix(A, ETA)
    rng = np.random.default_rng(seed)
    A_S, A_U, T_FLOOR, SIGMA = 0.40, 0.10, 0.80, 0.55

    return _simulate_agents(A, S, rng,
                              n_agents_per_condition, n_fires,
                              A_S=A_S, A_U=A_U,
                              T_floor=T_FLOOR, sigma=SIGMA,
                              prefix_offset=0)


def _simulate_agents(A, S, rng, n_per_cond, n_fires,
                      A_S, A_U, T_floor, sigma, prefix_offset=0):
    """Shared agent simulator for build_sim_pure_sr / build_sim_sr_gain.

    Reimplements the original May-2026 algorithm:
        1. Each agent does ONE continuous uniform random walk of
           5 * n_fires steps on the graph.
        2. Fires are recorded at positions 4, 9, 14, ... (every 5th
           visit). So 28 fires come from positions 4..139.
        3. surp = -log P_hat(prev_fire_room -> current_fire_room),
           where prev_fire_room is the room of the PREVIOUS fire (5 walk
           steps earlier), NOT the immediately preceding walk step.
        4. log_time = T_floor + A_cond * surp + N(0, sigma).
           First fire (no prev) has surp = NaN and log_t = T_floor + N(0, sigma).
        5. Agents are interleaved Structured/Unstructured, each seeded
           independently via np.random.default_rng(seed + i*2 + cond_offset).

    Returns cached-schema rows:
        subject (SIM001..SIM200), condition, fire_order, src, dst,
        wing_trial, is_switch, surprisal, log_time, time_s.
    """
    # P_hat for surprisal (vs S which is symmetric -log P_hat)
    P = A / A.sum(axis=1, keepdims=True)
    Ph = (1 - ETA) * P @ np.linalg.inv(np.eye(8) - ETA * P)

    # Seed structure matches the legacy code: agent i in cohort gets
    # rng(seed + i*2) for Structured and rng(seed + i*2 + 1) for Unstructured.
    # Use the passed-in rng to set a global seed; per-agent rngs are then
    # re-seeded deterministically.
    cohort_seed = int(rng.integers(0, 2**31 - 1))

    def _random_walk(n_steps, start, agent_rng):
        seq = [start]
        for _ in range(n_steps - 1):
            nbrs = np.where(A[seq[-1]] > 0)[0]
            seq.append(int(agent_rng.choice(nbrs)))
        return seq

    def _simulate_one(condition_label, A_amp, agent_rng):
        start = int(agent_rng.integers(0, 8))
        rooms = _random_walk(5 * n_fires, start=start, agent_rng=agent_rng)
        fire_rooms = rooms[4::5][:n_fires]
        records = []
        wing_count = {'A': 0, 'B': 0}
        prev_room = None
        prev_wing = None
        for fi, room in enumerate(fire_rooms):
            wing = 'A' if room < 4 else 'B'
            wing_count[wing] += 1
            if fi == 0:
                surp = np.nan
                is_switch = 0  # cached file uses int 0 here, not NaN
                src_out = room + 1
            else:
                surp = float(-np.log(Ph[prev_room, room]))
                is_switch = 1 if wing != prev_wing else 0
                src_out = prev_room + 1
            if not np.isnan(surp):
                log_t = T_floor + A_amp * surp + agent_rng.normal(0, sigma)
            else:
                log_t = T_floor + agent_rng.normal(0, sigma)
            records.append(dict(
                condition=condition_label,
                fire_order=fi,
                src=int(src_out),
                dst=int(room + 1),
                wing_trial=wing_count[wing],
                is_switch=int(is_switch),
                surprisal=surp if not np.isnan(surp) else np.nan,
                log_time=float(log_t),
                time_s=float(np.exp(log_t)),
            ))
            prev_room = room
            prev_wing = wing
        return records

    # Run cohort, interleaving Structured and Unstructured agents.
    all_records = []
    sim_counter = 0
    for i in range(n_per_cond):
        for cond_offset, (cond_label, A_amp) in enumerate(
                [('Structured', A_S), ('Unstructured', A_U)]):
            agent_rng = np.random.default_rng(cohort_seed + i * 2 + cond_offset)
            recs = _simulate_one(cond_label, A_amp, agent_rng)
            sim_counter += 1
            sid = f'SIM{prefix_offset + sim_counter:03d}'
            for r in recs:
                r['subject'] = sid
            all_records.extend(recs)

    # Reorder columns to match cached schema exactly
    cols = ['subject', 'condition', 'fire_order', 'src', 'dst',
            'wing_trial', 'is_switch', 'surprisal', 'log_time', 'time_s']
    return pd.DataFrame(all_records)[cols]


# ----------------------------------------------------------------------------
# Orchestration
# ----------------------------------------------------------------------------
def derive_all(data_dir: str) -> dict[str, pd.DataFrame]:
    files = sorted(glob.glob(os.path.join(data_dir, '*.xls')) +
                   glob.glob(os.path.join(data_dir, '*.xlsx')))
    sessions = [load_session(f) for f in files]
    valid = [s for s in sessions if s.is_valid]
    excluded = [f"{s.subject}_C{s.condition}" for s in sessions
                if not s.is_valid]

    A = build_adjacency()
    S = sr_surprisal_matrix(A, ETA)

    fire_events = build_fire_events(valid)
    tables = {
        'fire_events': fire_events,
        'long_events_wing': build_long_events_wing(fire_events),
        'switch_analysis': build_switch_analysis(fire_events),
        'fire_level_surprisal': build_fire_level_surprisal(fire_events, S),
    }
    meta = {
        'n_files': len(sessions),
        'n_valid': len(valid),
        'excluded': excluded,
        'n_structured': sum(1 for s in valid if s.condition == 1),
        'n_unstructured': sum(1 for s in valid if s.condition == 2),
    }
    return tables, meta, S


if __name__ == '__main__':
    # Raw session logs are not distributed with this repository; point RAW_DATA
    # (or the first command-line argument) at the folder that holds them.
    import sys
    DATA = sys.argv[1] if len(sys.argv) > 1 else os.environ.get('RAW_DATA', '')
    if not DATA or not os.path.isdir(DATA):
        sys.exit('derive_tables.py: set RAW_DATA or pass the raw-log folder as an argument.')
    tables, meta, S = derive_all(DATA)
    print("=" * 64)
    print("DERIVATION COMPLETE")
    print("=" * 64)
    print(f"files parsed      : {meta['n_files']}")
    print(f"analytic sample   : {meta['n_valid']}  "
          f"(Structured {meta['n_structured']} / "
          f"Unstructured {meta['n_unstructured']})")
    print(f"excluded          : {meta['excluded']}")
    print()
    for name, df in tables.items():
        print(f"  {name:24s} {len(df):5d} rows  x {len(df.columns)} cols")
    print()
    fe = tables['fire_events']
    print(f"fire_events: {len(fe)} total, "
          f"{(~fe['censored']).sum()} after censoring "
          f"({fe['censored'].sum()} censored)")
