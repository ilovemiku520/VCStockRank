"""BaoStock execution inputs kept separate from v4 training features and caches."""
from __future__ import annotations

import contextlib
from datetime import date, datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import re
import socket
import time
import uuid

import pandas as pd

FIELDS = 'date,open,high,low,close,volume,amount,pctChg,turn,tradestatus,isST'
SCHEMA = 'qfq_execution_v1'


def checked_rows(result, fields):
    """A later BaoStock page can fail after a successful initial response."""
    expected = fields.split(',')
    if result is None or result.error_code != '0':
        raise ValueError('BaoStock initial request failed.')
    if list(result.fields) != expected:
        raise ValueError('Unexpected BaoStock field order.')
    rows = []
    while result.next():
        row = result.get_row_data()
        if len(row) != len(expected):
            raise ValueError('Truncated BaoStock row.')
        if rows and row[0] <= rows[-1][0]:
            raise ValueError('Repeated or unordered BaoStock dates.')
        rows.append(row)
    if result.error_code != '0':
        raise ValueError('BaoStock pagination failed.')
    return rows


def read_bars(payload, code, start, end):
    """Validate a plain 11-field local snapshot or a versioned execution cache."""
    if (payload.get('code') != code or str(payload.get('adjustflag')) != '2'
            or payload.get('fields', FIELDS) != FIELDS or payload.get('schema', SCHEMA) != SCHEMA):
        raise ValueError(f'{code}: unexpected ticker, adjustment, or schema.')
    if payload['start'] > start or payload['end'] < end:
        raise ValueError(f'{code}: requested history outside snapshot.')
    records = []
    last = None
    for row in payload['rows']:
        if len(row) != len(FIELDS.split(',')):
            raise ValueError(f'{code}: need 11 fields including tradestatus and volume.')
        day = row[0]
        if day != date.fromisoformat(day).isoformat() or (last and day <= last):
            raise ValueError(f'{code}: duplicate or unordered date {day}.')
        last = day
        if day < start or day > end:
            continue
        price = float(row[4])
        if not math.isfinite(price) or price <= 0:
            raise ValueError(f'{code} {day}: invalid valuation price.')
        state = str(row[9])
        if state not in ('0', '1'):
            raise ValueError(f'{code} {day}: missing or invalid tradestatus.')
        # A blank volume is documented in actual suspended rows. Never impute it.
        if row[5] in (None, '') and state == '0':
            volume = float('nan')
        else:
            if row[5] in (None, ''):
                raise ValueError(f'{code} {day}: missing volume for trading stock.')
            volume = float(row[5])
            if not math.isfinite(volume) or volume < 0:
                raise ValueError(f'{code} {day}: invalid volume.')
        records.append((day, code, price, volume, int(state)))
    # The end supplied by the replay is the final signal session, not a calendar cutoff.
    if not records or records[-1][0] != end:
        raise ValueError(f'{code}: missing last expected trading session {end}.')
    return records


def fetch(code, start, end, attempts=3):
    """Fetch sequentially with a fresh login on retry and no global timeout changes left behind."""
    import baostock as bs
    old_timeout = socket.getdefaulttimeout()
    try:
        socket.setdefaulttimeout(20)
        for attempt in range(attempts):
            try:
                if bs.login().error_code != '0':
                    raise RuntimeError('BaoStock login failed.')
                rows = checked_rows(bs.query_history_k_data_plus(
                    code=code, fields=FIELDS, start_date=start, end_date=end,
                    frequency='d', adjustflag='2'), FIELDS)
                payload = dict(schema=SCHEMA, fields=FIELDS, code=code, start=start, end=end,
                               retrieved_at=datetime.now(timezone.utc).isoformat(), adjustflag='2', rows=rows)
                read_bars(payload, code, start, end)
                return payload
            except Exception as exc:
                if attempt + 1 == attempts:
                    raise RuntimeError(f'{code}: download failed after {attempts} attempts: {exc}') from exc
            finally:
                with contextlib.suppress(Exception):
                    bs.logout()
            time.sleep(2 + attempt)
    finally:
        socket.setdefaulttimeout(old_timeout)


def execution_panel(codes, start, end, *, raw=None, cache=None, expected=None):
    """Offline input is strict. Only an explicit cache argument enables network access."""
    if (raw is None) == (cache is None):
        raise ValueError('Choose offline raw files or an online cache.')
    if (date.fromisoformat(start).isoformat() != start or date.fromisoformat(end).isoformat() != end
            or start > end or not codes):
        raise ValueError('Invalid date interval or empty stock universe.')
    all_records, manifest, spans = [], {}, {}
    for code in sorted(codes):
        if not re.fullmatch(r'(?:sh|sz)\.[0-9]{6}', code):
            raise ValueError(f'Unexpected ticker {code!r}')
        path = (Path(raw) / f'{code}.json' if raw is not None else
                Path(cache) / f'{code}_{start}_{end}_{SCHEMA}.json')
        if raw is not None or path.exists():
            blob = path.read_bytes()
            source = json.loads(blob)
            if cache is not None and (source.get('schema') != SCHEMA or source.get('fields') != FIELDS):
                raise ValueError(f'{code}: refusing incompatible cache {path}.')
        else:
            source = fetch(code, start, end)
            blob = json.dumps(source, ensure_ascii=False).encode('utf8')
            time.sleep(.12)
        records = read_bars(source, code, start, end)
        span = [r[0] for r in records]
        if expected is not None:
            info = expected[code]
            if (len(span),span[0],span[-1]) != (int(info['rows']),info['first_date'],info['last_date']):
                raise ValueError(f'{code}: historical coverage differs from the source run.')
        if cache is not None and not path.exists():
            path.parent.mkdir(exist_ok=True, parents=True)
            tmp = path.with_suffix('.' + uuid.uuid4().hex + '.tmp')
            try:
                tmp.write_bytes(blob)
                tmp.replace(path)
            finally:
                tmp.unlink(missing_ok=True)
        spans[code] = span
        manifest[code] = dict(sha256=hashlib.sha256(blob).hexdigest(), rows=len(span),
                              first=span[0], last=span[-1], retrieved_at=source.get('retrieved_at'))
        all_records.extend(records)
    calendar = sorted(set(day for span in spans.values() for day in span))
    for code, span in spans.items():
        if span != calendar[calendar.index(span[0]):]:
            raise ValueError(f'{code}: missing an interior session. Supply complete bars including halts.')
    frame = pd.DataFrame(all_records, columns=['date','stock','close','volume','tradestatus'])
    frame['date'] = pd.to_datetime(frame.date)
    return frame.set_index(['date','stock']).sort_index(), manifest
