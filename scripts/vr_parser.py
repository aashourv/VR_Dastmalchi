"""
Robust universal parser for the VR spatial-learning raw session files.

Handles four on-disk formats, dispatched on byte signature (NOT extension):
  (1) SpreadsheetML 2003 XML saved as .xls    -> _parse_spreadsheetml
  (2) malformed SpreadsheetML (regex recovery) -> _parse_spreadsheetml_tolerant
  (3) legacy OLE2 / BIFF .xls (Excel 97-2003) -> _parse_biff   (via xlrd)
  (4) modern OOXML .xlsx                      -> _parse_xlsx

Every file is expected to have three worksheets: Camera, Extinguishers, Rooms.

Public API
----------
parse_file(path) -> (sheets: dict[str, list[list]], fmt: str)
load_session(path) -> SessionData      (structured, validated)
"""
from __future__ import annotations
import os, re, zipfile
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field

SS = 'urn:schemas-microsoft-com:office:spreadsheet'


# ----------------------------------------------------------------------------
# Format (1): SpreadsheetML 2003 XML
# ----------------------------------------------------------------------------
def _rows_from_ss_worksheet(ws):
    rows = []
    table = ws.find(f'{{{SS}}}Table')
    if table is None:
        return rows
    for row in table.findall(f'{{{SS}}}Row'):
        cells, col = [], 0
        for cell in row.findall(f'{{{SS}}}Cell'):
            idx = cell.get(f'{{{SS}}}Index')
            if idx is not None:
                col = int(idx) - 1
                while len(cells) < col:
                    cells.append(None)
            data = cell.find(f'{{{SS}}}Data')
            cells.append(data.text if data is not None else None)
            col += 1
        rows.append(cells)
    return rows


def _parse_spreadsheetml(path, text=None):
    if text is None:
        with open(path, 'rb') as f:
            text = f.read().decode('utf-8-sig', errors='replace')
    root = ET.fromstring(text)
    sheets = {}
    for ws in root.iter(f'{{{SS}}}Worksheet'):
        sheets[ws.get(f'{{{SS}}}Name')] = _rows_from_ss_worksheet(ws)
    return sheets


# ----------------------------------------------------------------------------
# Format (2): malformed SpreadsheetML -- regex recovery
# ----------------------------------------------------------------------------
def _parse_spreadsheetml_tolerant(path):
    with open(path, 'rb') as f:
        text = f.read().decode('utf-8-sig', errors='replace')
    m = re.search(r'<\?xml|<Workbook', text)
    if m:
        text = text[m.start():]
    try:
        return _parse_spreadsheetml(path, text=text)
    except ET.ParseError:
        pass
    sheets = {}
    for wm in re.finditer(
            r'<Worksheet[^>]*ss:Name="([^"]*)"[^>]*>(.*?)</Worksheet>',
            text, re.DOTALL):
        name, body = wm.group(1), wm.group(2)
        rows = []
        for rm in re.finditer(r'<Row[^>]*>(.*?)</Row>', body, re.DOTALL):
            cells, col = [], 0
            for cm in re.finditer(
                    r'<Cell([^>]*)>\s*(?:<Data[^>]*>(.*?)</Data>)?\s*</Cell>',
                    rm.group(1), re.DOTALL):
                attrs, val = cm.group(1), cm.group(2)
                im = re.search(r'ss:Index="(\d+)"', attrs)
                if im:
                    col = int(im.group(1)) - 1
                    while len(cells) < col:
                        cells.append(None)
                cells.append(val if val not in (None, '') else None)
                col += 1
            rows.append(cells)
        sheets[name] = rows
    return sheets


# ----------------------------------------------------------------------------
# Format (3): legacy OLE2 / BIFF .xls
# ----------------------------------------------------------------------------
def _parse_biff(path):
    import xlrd  # noqa: only needed for this branch
    wb = xlrd.open_workbook(path)
    sheets = {}
    for sn in wb.sheet_names():
        sh = wb.sheet_by_name(sn)
        rows = []
        for r in range(sh.nrows):
            row = []
            for c in range(sh.ncols):
                v = sh.cell_value(r, c)
                # normalise: xlrd hands back floats for numeric cells; keep the
                # raw string form the other parsers produce so downstream
                # extraction logic is identical across formats.
                if v == '':
                    row.append(None)
                elif isinstance(v, float):
                    # integers stay integer-looking; everything else verbatim
                    row.append(str(int(v)) if v.is_integer() else repr(v))
                else:
                    row.append(str(v))
            rows.append(row)
        sheets[sn] = rows
    return sheets


# ----------------------------------------------------------------------------
# Format (4): modern OOXML .xlsx
# ----------------------------------------------------------------------------
def _parse_xlsx(path):
    XLNS = 'http://schemas.openxmlformats.org/spreadsheetml/2006/main'
    RELNS = 'http://schemas.openxmlformats.org/package/2006/relationships'
    RNS = 'http://schemas.openxmlformats.org/officeDocument/2006/relationships'
    with zipfile.ZipFile(path) as z:
        shared = []
        if 'xl/sharedStrings.xml' in z.namelist():
            sst = ET.fromstring(z.read('xl/sharedStrings.xml'))
            for si in sst.findall(f'{{{XLNS}}}si'):
                shared.append(''.join(t.text or ''
                                      for t in si.iter(f'{{{XLNS}}}t')))
        wb = ET.fromstring(z.read('xl/workbook.xml'))
        rels = ET.fromstring(z.read('xl/_rels/workbook.xml.rels'))
        rid_to_target = {r.get('Id'): r.get('Target')
                         for r in rels.findall(f'{{{RELNS}}}Relationship')}
        sheets = {}
        for sh in wb.find(f'{{{XLNS}}}sheets').findall(f'{{{XLNS}}}sheet'):
            name = sh.get('name')
            target = rid_to_target[sh.get(f'{{{RNS}}}id')]
            if not target.startswith('xl/'):
                target = 'xl/' + target
            ws = ET.fromstring(z.read(target))
            rows = []
            for row in ws.iter(f'{{{XLNS}}}row'):
                cells, col = [], 0
                for c in row.findall(f'{{{XLNS}}}c'):
                    ref = c.get('r') or ''
                    cm = re.match(r'([A-Z]+)', ref)
                    if cm:
                        ci = 0
                        for ch in cm.group(1):
                            ci = ci * 26 + (ord(ch) - 64)
                        ci -= 1
                        while len(cells) < ci:
                            cells.append(None)
                        col = ci
                    v = c.find(f'{{{XLNS}}}v')
                    val = v.text if v is not None else None
                    if c.get('t') == 's' and val is not None:
                        val = shared[int(val)]
                    cells.append(val)
                    col += 1
                rows.append(cells)
            sheets[name] = rows
    return sheets


# ----------------------------------------------------------------------------
# Dispatcher
# ----------------------------------------------------------------------------
def parse_file(path):
    """Dispatch on real content signature, not file extension."""
    with open(path, 'rb') as f:
        head = f.read(8)
    if head[:4] == b'\xd0\xcf\x11\xe0':          # OLE2 / BIFF
        return _parse_biff(path), 'biff'
    if head[:2] == b'PK':                         # zip => xlsx
        return _parse_xlsx(path), 'xlsx'
    try:
        return _parse_spreadsheetml(path), 'spreadsheetml'
    except ET.ParseError:
        return _parse_spreadsheetml_tolerant(path), 'spreadsheetml-recovered'


# ----------------------------------------------------------------------------
# Structured extraction
# ----------------------------------------------------------------------------
@dataclass
class FireEvent:
    index: int            # Extinguishers col A (1-based counter)
    room: int             # Extinguishers col B  -> room number 1..8
    time_to_extinguish: float   # Extinguishers col C  -> seconds (the DV)
    delay: str | None = None    # Extinguishers col G  -> 'NO' / 'Obj Fall' (U14+)


@dataclass
class RoomVisit:
    order: int            # chronological index
    room: int             # room number 1..8
    n_obj: int | None = None    # Rooms col B -> furniture interacted with (U14+)


@dataclass
class SessionData:
    subject: str                       # e.g. 'U1', '1U31'
    condition: int                     # 1 = Structured (C1), 2 = Unstructured (C2)
    fmt: str                           # which parser branch handled the file
    scene: str | None
    fires: list[FireEvent] = field(default_factory=list)
    room_visits: list[RoomVisit] = field(default_factory=list)
    camera: list[tuple[float, float, float, float]] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    @property
    def n_fires(self):
        return len(self.fires)

    @property
    def n_room_visits(self):
        return len(self.room_visits)

    @property
    def is_valid(self):
        # an analysable session must have at least one fire event
        return self.n_fires > 0


_ROOM_RE = re.compile(r'Room\s*0*([1-8])', re.IGNORECASE)
_NUM_RE = re.compile(r'^-?\d+(?:\.\d+)?$')


def _to_float(x):
    if x is None:
        return None
    s = str(x).strip()
    return float(s) if _NUM_RE.match(s) else None


def _to_int(x):
    f = _to_float(x)
    return int(f) if f is not None and float(f).is_integer() else None


def _room_num(x):
    if x is None:
        return None
    m = _ROOM_RE.search(str(x))
    return int(m.group(1)) if m else None


def _parse_camera_pos(x):
    """'(-4.818, 7.295, 18.970)' -> (-4.818, 7.295, 18.970)."""
    if x is None:
        return None
    m = re.findall(r'-?\d+\.?\d*', str(x))
    if len(m) >= 3:
        return float(m[0]), float(m[1]), float(m[2])
    return None


def load_session(path) -> SessionData:
    """Parse one raw file into a validated SessionData object."""
    fname = os.path.basename(path)
    # filename convention: <subject>_C<cond>.xls[x]   e.g. U1_C1.xls, 1U31_C1.xls
    m = re.match(r'(.+?)_C([12])\.xls', fname, re.IGNORECASE)
    if not m:
        raise ValueError(f"Cannot parse subject/condition from filename: {fname}")
    subject, condition = m.group(1), int(m.group(2))

    sheets, fmt = parse_file(path)
    sess = SessionData(subject=subject, condition=condition, fmt=fmt, scene=None)

    # scene id from any sheet header row
    for rows in sheets.values():
        if rows and rows[0] and rows[0][0] and str(rows[0][0]).startswith('Scene='):
            sess.scene = str(rows[0][0]).split('=', 1)[1]
            break

    # --- Extinguishers -> fire events --------------------------------------
    ext = sheets.get('Extinguishers', [])
    for row in ext:
        if not row or row[0] is None:
            continue
        idx = _to_int(row[0])
        if idx is None:           # skip 'Scene=...', 'PlayModeStarted', headers
            continue
        room = _room_num(row[1]) if len(row) > 1 else None
        tte = _to_float(row[2]) if len(row) > 2 else None
        delay = None
        if len(row) > 6 and row[6] not in (None, ''):
            delay = str(row[6]).strip()
        if room is None or tte is None:
            sess.warnings.append(f"fire #{idx}: missing room/time, skipped")
            continue
        sess.fires.append(FireEvent(index=idx, room=room,
                                    time_to_extinguish=tte, delay=delay))

    # --- Rooms -> chronological room-visit sequence ------------------------
    rooms = sheets.get('Rooms', [])
    order = 0
    for row in rooms:
        if not row or row[0] is None:
            continue
        rn = _room_num(row[0])
        if rn is None:            # skip session-start banner lines
            continue
        order += 1
        n_obj = _to_int(row[1]) if len(row) > 1 else None
        sess.room_visits.append(RoomVisit(order=order, room=rn, n_obj=n_obj))

    # --- Camera -> trajectory ----------------------------------------------
    cam = sheets.get('Camera', [])
    for row in cam:
        if not row or row[0] is None:
            continue
        t = _to_float(row[0])
        if t is None:             # header / 'Scene=' line
            continue
        pos = _parse_camera_pos(row[1]) if len(row) > 1 else None
        if pos is not None:
            sess.camera.append((t, *pos))

    # --- internal consistency checks ---------------------------------------
    bad_rooms = [f.index for f in sess.fires if not (1 <= f.room <= 8)]
    if bad_rooms:
        sess.warnings.append(f"fire room out of range 1-8 at indices {bad_rooms}")
    idxs = [f.index for f in sess.fires]
    if idxs and idxs != list(range(1, len(idxs) + 1)):
        sess.warnings.append("fire index column is not a clean 1..N sequence")
    if sess.camera:
        xs = {round(c[1], 3) for c in sess.camera}
        ys = {round(c[2], 3) for c in sess.camera}
        zs = {round(c[3], 3) for c in sess.camera}
        if len(xs) == 1 and len(ys) == 1 and len(zs) == 1:
            sess.warnings.append("camera position is frozen (no movement) "
                                 "-- likely a technical dropout")
    if not sess.is_valid:
        sess.warnings.append("NO FIRE EVENTS -- session is not analysable")

    return sess
