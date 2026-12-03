"""Booth listing policy for Sora Art Market (invented test data)."""


def cache_ttl(settings):
    """Return the cache TTL in seconds, read as settings['cache']['ttl'].

    No default on purpose: a missing 'cache' or 'ttl' key raises KeyError.
    With the bundled settings.json this returns 30.
    """
    return settings['cache']['ttl']


def visible_booths(booths, max_items=10):
    """Return booths sorted by 'id', at most the given limit (default 10).

    A limit of 0 or less returns an empty list.
    """
    return sorted(booths, key=lambda b: b['id'])[:max(0, max_items)]
