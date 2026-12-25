# SPDX-FileCopyrightText: 2026 The Particles authors
#
# SPDX-License-Identifier: Apache-2.0

"""The author identity an importer stamps on a snapshot (security review RC12).

The ``AUTHOR`` trust tier reads ``Snapshot.author_id``, so a wrong one lends a
stranger the weight the operator gave somebody else. Every importer builds it
with :func:`author_id_for`, and passes only an account the host it fetched from
vouched for: never a name taken from the URL, and never one host's word about
an account on another. A redirect can put another host behind the address, so
the fetch itself is held to the host it asked with
:func:`~particles.http.require_same_host` before the answer is read
(security review 2026-12-23-1, RD2 and RD5).
"""

from __future__ import annotations


def author_id_for(platform: str, account: object, *, instance: str | None = None) -> str | None:
    """Return ``platform:account``, or ``None`` when no account was vouched for.

    Args:
        platform: The identifier's prefix (``github``, ``mastodon``, ``hn``, ``reddit``).
        account: The account the fetched host named, or ``None``.
        instance: On a federated platform, the host the status was fetched
            from. The account is always qualified with it, and one that names
            another instance is refused, since only an account's own instance
            can say who wrote as it.
    """
    if not isinstance(account, str) or not account or any(c.isspace() for c in account):
        return None
    if instance is None:
        return f"{platform}:{account}"
    user, at, host = account.partition("@")
    home = instance.lower()
    if not user or (at and host.lower() != home):
        return None
    return f"{platform}:{user}@{home}"
