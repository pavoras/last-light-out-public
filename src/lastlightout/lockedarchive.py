"""Archive requests on single stars of test files, with the lock.

``archive.tap_sync`` and ``archive.datalink_epoch`` refuse such stars and take no lock. These two do the same with a
lock: the opening is recorded before the request is sent, and the ids of a reply are checked as well.
"""
from __future__ import annotations

from . import archive, testlock


def tap_sync(query, ids, lock, *, manifest_path=None, **kw):
    """As ``archive.tap_sync``, for a query on the sources ``ids``; the reply must hold source_id, and no others."""
    testlock.require_open_ids(ids, lock)
    resp = archive.tap_sync_raw(query, **kw)
    if manifest_path:
        archive.record(resp, manifest_path)
    d = archive.parse_tap_csv(resp.content)
    if "source_id" not in d.columns or not set(d.source_id) <= {int(i) for i in ids}:
        raise ValueError("the reply must hold source_id, of the sources asked for only")
    return d, resp, len(d) >= archive.TAP_ROW_CAP


def datalink_epoch(ids, lock, *, manifest_path=None, **kw):
    """As ``archive.datalink_epoch``."""
    ids = [int(i) for i in ids]
    testlock.require_open_ids(ids, lock)
    resp = archive.request(archive.datalink_epoch_url(ids), data=None, **kw)
    if manifest_path:
        archive.record(resp, manifest_path)
    return resp
