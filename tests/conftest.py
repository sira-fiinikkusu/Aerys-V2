"""Use generic house names before any application import."""
import json
import os
import sys

GENERIC_HOUSE_NAMES = {"wife": "Robin", "friends": "Alex, Jordan, Casey, Riley", "friend": "Alex",
                       "colleague": "Riley", "aside": "Morgan"}
os.environ["AERYS_HOUSE_NAMES"] = json.dumps(GENERIC_HOUSE_NAMES)

# No test reads the machine's own .env: on a box that has one, every Settings() in a test held its real logins (the forge's
# nightly run was red for it from 12/23 on).
from aerys_v2.config import Settings  # noqa: E402

Settings.model_config["env_file"] = None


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
    if (chain := sys.modules.get("aerys_v2.job_chain")) is not None:
        chain.keep_in(None)             # the runaway brake's: a test that builds her stack left it on a database that isn't there


@pytest.hookimpl(tryfirst=True)
def pytest_pyfunc_call(pyfuncitem):
    """Each test runs in its own copy of the context, as each turn does live. A test that runs a whole turn in this
    thread sets the per-turn variables (service.ask: RECALLED, the reflex ones), and the next test used to find them."""
    import contextvars
    import inspect

    if inspect.iscoroutinefunction(pyfuncitem.obj):
        return None                                     # an async plugin's business
    args = {name: pyfuncitem.funcargs[name] for name in pyfuncitem._fixtureinfo.argnames}
    contextvars.copy_context().run(pyfuncitem.obj, **args)
    return True
