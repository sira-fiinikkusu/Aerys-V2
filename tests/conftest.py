"""Use generic house names before any application import."""
import json
import os

GENERIC_HOUSE_NAMES = {"wife": "Robin", "friends": "Alex, Jordan, Casey, Riley", "friend": "Alex",
                       "colleague": "Riley", "aside": "Morgan"}
os.environ["AERYS_HOUSE_NAMES"] = json.dumps(GENERIC_HOUSE_NAMES)


import pytest  # noqa: E402


@pytest.fixture(autouse=True)
def _g3_store_reset():
    """G3's store is per process (email_drafts.install, by the factory): no test leaks one into the next."""
    from aerys_v2 import email_drafts, email_sent
    email_drafts.install(None, required=False)
    email_sent.install(None)            # fence item 18: the sent ledger is per process too
    yield
    email_drafts.install(None, required=False)
    email_sent.install(None)
