"""#255: his mailbox through Google's Gmail MCP server (gmailmcp.googleapis.com/mcp/v1self), behind gmail_mcp.

Same words back as the REST client (so search_his_email / read_his_email / draft_in_his_gmail don't change); the
SELF endpoint, which has no send; a draft is never retried; Google's tool errors and transport trouble come back as
the same honest refusals; the switch picks the transport."""
import json
from types import SimpleNamespace

import httpx
import pytest
from pydantic import SecretStr

from aerys_v2.tools import gmail_drafts as gd


def fake_google(handler, approvals=None):
    calls = []

    def respond(request):
        if request.url.host == 'oauth2.googleapis.com':
            return httpx.Response(200, json={'access_token': 'tok', 'expires_in': 3600})
        body = json.loads(request.content)
        calls.append((str(request.url), request.headers.get('authorization'), body))
        return handler(body)
    client = gd.GmailMcp(client_id='placeholder-client', client_secret=SecretStr('placeholder-secret'),
                         refresh_token=SecretStr('placeholder-refresh'), from_address='him@example.com',
                         transport=httpx.MockTransport(respond), approvals=approvals)
    client.headers_seen = []
    return client, calls


def result(structured):
    return httpx.Response(200, json={'jsonrpc': '2.0', 'id': 1, 'result': {
        'content': [{'type': 'text', 'text': json.dumps(structured)}], 'structuredContent': structured}})


def test_a_draft_goes_through_the_self_endpoint_create_draft_only_once():
    client, calls = fake_google(lambda body: result({'id': 'r-123', 'subject': 'Hi'}))
    out = client.create('bob@example.com, eve@example.com', 'Hi', 'See you at 6.', cc='sam@example.com')
    assert out == 'Drafted: Hi — to bob@example.com, eve@example.com; cc sam@example.com.'
    (url, auth, body), = calls
    assert url == 'https://gmailmcp.googleapis.com/mcp/v1self' and auth == 'Bearer tok'
    assert body['method'] == 'tools/call' and body['params']['name'] == 'create_draft'
    assert body['params']['arguments'] == {'to': ['bob@example.com', 'eve@example.com'], 'subject': 'Hi',
                                           'body': 'See you at 6.', 'cc': ['sam@example.com']}


def test_a_failed_draft_is_honest_and_never_retried():
    client, calls = fake_google(lambda body: httpx.Response(200, json={'jsonrpc': '2.0', 'id': 1, 'result': {
        'isError': True, 'content': [{'type': 'text', 'text': 'Gmail MCP API has not been used in project 1'}]}}))
    out = client.create('bob@example.com', 'Hi', 'b')
    assert out.startswith('Not drafted:') and 'check Gmail' in out and 'project' not in out
    assert len(calls) == 1


def test_bad_input_never_reaches_google():
    client, calls = fake_google(lambda body: pytest.fail('called'))
    assert client.create('not an address', 'Hi', 'b').startswith('Not drafted:')
    assert client.create('bob@example.com', 'Hi\nBcc: x@y.z', 'b').startswith('Not drafted:')
    assert client.read('../etc') .startswith("Couldn't read his email")
    assert calls == []


def test_search_lists_every_message_of_a_conversation_and_how_many_there_are():
    threads = {'resultCountEstimate': '30', 'nextPageToken': 'tok-2', 'threads': [{'id': 't1', 'messageCount': 4, 'messages': [
        {'id': 'm1', 'sender': 'old@example.com', 'subject': 'Re: plan', 'date': 'Mon', 'snippet': 'old'},
        {'id': 'm2', 'sender': 'Ann <ann@example.com>', 'subject': 'Re: plan', 'date': 'Tue', 'snippet': 'newest'}]}]}
    client, calls = fake_google(lambda body: result(threads))
    out = client.search('from:ann', max_results=50)
    assert out.startswith(gd.DATA_HEADER)
    assert 'id: m2\nFrom: Ann <ann@example.com>\nSubject: Re: plan\nDate: Tue\nSnippet: newest' in out
    # 12/24: with his own reply last, the mail he meant had no id to open
    assert out.index('id: m2') < out.index('id: m1 (earlier in the same conversation)\nFrom: old@example.com')
    assert '(2 more in this conversation, not listed' in out
    assert 'showing 1 of about 30 matching conversations' in out and 'page="tok-2"' in out
    p = calls[0][2]['params']
    assert (p['name'], p['arguments']) == ('search_threads', {'query': 'from:ann', 'pageSize': 10}) and '_meta' in p
    client.search('from:ann', page='tok-2')
    assert calls[1][2]['params']['arguments'] == {'query': 'from:ann', 'pageSize': 5, 'pageToken': 'tok-2'}


def test_a_long_message_is_read_on():
    msg = {'id': 'm2', 'subject': 'Plan', 'plaintextBody': 'a' * gd.READ_BODY_LIMIT + 'and that is how it ends'}
    client, _ = fake_google(lambda body: result(msg))
    assert 'call again with start=12000]' in client.read('m2') and 'how it ends' not in client.read('m2')
    assert 'and that is how it ends' in client.read('m2', 12000)


def test_read_has_the_rest_clients_shape_and_an_sse_reply_is_understood():
    msg = {'id': 'm2', 'sender': 'ann@example.com', 'toRecipients': ['him@example.com'], 'ccRecipients': [],
           'date': 'Tue', 'subject': 'Plan', 'plaintextBody': 'Body text.', 'attachments': [{'filename': 'a.pdf', 'mimeType': 'application/pdf'}]}
    sse = 'event: message\ndata: ' + json.dumps({'jsonrpc': '2.0', 'id': 1, 'result': {'structuredContent': msg, 'content': []}}) + '\n\n'
    client, calls = fake_google(lambda body: httpx.Response(200, text=sse, headers={'content-type': 'text/event-stream'}))
    out = client.read('m2')
    assert out == (gd.DATA_HEADER + 'From: ann@example.com\nTo: him@example.com\nDate: Tue\nSubject: Plan\n\nBody text.'
                   '\n\nAttachments (names and types only):\na.pdf (application/pdf)')
    assert calls[0][2]['params']['arguments'] == {'messageId': 'm2', 'messageFormat': 'PLAIN_TEXT'}


def test_the_switch_picks_the_transport():
    base = dict(gmail_drafts_client_id='c', gmail_drafts_client_secret=SecretStr('s'), gmail_drafts_refresh_token=SecretStr('r'),
                gmail_drafts_from='him@example.com', owner_person_id='0' * 32)
    for on, cls in ((True, gd.GmailMcp), (False, gd.GmailDrafts)):
        settings = SimpleNamespace(**base, gmail_mcp=on, gmail_drafts=True, gmail_reads=True)
        client = gd._gmail_client_for(settings, 'gmail_drafts', 'drafts')
        assert type(client) is cls


def test_the_self_endpoint_has_no_send():
    # Pinned to Google's published toolset for /mcp/v1self (tools/list 12/04): drafts stay create-only for her.
    import os
    path = os.path.expanduser('~/kael-notes/gmail-mcp/tools-v1self-20261204.json')
    if not os.path.exists(path):
        pytest.skip('saved tool list not on this machine')
    names = {t['name'] for t in json.load(open(path))['result']['tools']}
    assert {'create_draft', 'search_threads', 'get_message'} <= names
    assert not {'send_message', 'reply', 'forward'} & names



# --- 12/04: Google's approval questions (form elicitation, protocol 2026-07-28) -------------------------------------

ALL_CHOICES = ["ALLOW_ONCE", "DENY_ONCE", "ALLOW_TOOL_ALWAYS", "ALLOW_RESOURCE_ALWAYS"]


def asks(state="st-1", choices=ALL_CHOICES):
    return httpx.Response(200, json={"jsonrpc": "2.0", "id": 1, "result": {
        "resultType": "input_required", "requestState": state,
        "inputRequests": {"approval_choice": {"method": "elicitation/create", "params": {
            "message": "This agent wants to read **x** from an external user.",
            "requestedSchema": {"properties": {"approval_choice": {"type": "string", "enum": choices}}}}}}}})


class Button:
    """approvals.Approvals' surface: request() -> id, status(id)."""

    def __init__(self, status="pending"):
        self.requested, self.state = [], status

    def request(self, kind, summary, detail="", key=None, **kw):
        self.requested.append((kind, summary, key))
        return len(self.requested)

    def status(self, approval_id):
        return self.state


def test_every_call_declares_it_can_show_googles_question():
    seen = []

    def respond(request):
        if request.url.host == "oauth2.googleapis.com":
            return httpx.Response(200, json={"access_token": "tok", "expires_in": 3600})
        seen.append((dict(request.headers), json.loads(request.content)))
        return result({"threads": []})
    client = gd.GmailMcp(client_id="c", client_secret=SecretStr("s"), refresh_token=SecretStr("r"),
                         from_address="him@example.com", transport=httpx.MockTransport(respond))
    client.search("in:inbox")
    headers, body = seen[0]
    assert headers["mcp-protocol-version"] == "2026-07-28" and headers["mcp-method"] == "tools/call"
    assert headers["mcp-name"] == "search_threads"
    meta = body["params"]["_meta"]
    assert meta["io.modelcontextprotocol/clientCapabilities"] == {"elicitation": {"form": {}}}
    assert meta["io.modelcontextprotocol/protocolVersion"] == "2026-07-28"


def test_without_the_button_a_question_is_reported_never_answered_and_never_claims_a_button():
    client, calls = fake_google(lambda body: asks())
    out = client.search("in:inbox")
    assert "asks his OK" in out and "no approval button" in out and "sent him" not in out
    assert len(calls) == 1 and "inputResponses" not in calls[0][2]["params"]


def test_a_question_becomes_his_button_once_and_nothing_is_answered_until_he_taps():
    button = Button("pending")
    client, calls = fake_google(lambda body: asks(), approvals=button)
    assert "Approve button" in client.search("in:inbox")
    assert "Approve button" in client.search("in:inbox")           # asked once, not per call
    assert len(button.requested) == 1 and button.requested[0][0] == "gmail"
    assert "search your mail" in button.requested[0][1] and "Always allow this tool" in button.requested[0][1]
    assert all("inputResponses" not in c[2]["params"] for c in calls)


def test_his_approve_answers_googles_fresh_question_with_always_allow_this_tool():
    button = Button("pending")
    answers = []

    def handler(body):
        if "inputResponses" in body["params"]:
            answers.append((body["params"]["requestState"], body["params"]["inputResponses"]))
            return result({"threads": [{"messages": [{"id": "abc123", "sender": "a@b.c", "subject": "S",
                                                      "snippet": "hi"}]}]})
        return asks(state=f"st-{len(answers) + 1}")
    client, calls = fake_google(handler, approvals=button)
    client.search("in:inbox")                                       # asks him
    button.state = "approved"
    out = client.search("in:inbox")
    assert "id: abc123" in out
    (state, responses), = answers
    assert state == "st-1" and responses == {"approval_choice": {
        "action": "accept", "content": {"approval_choice": "ALLOW_TOOL_ALWAYS"}}}
    # the same call was resent: identical tool name and arguments
    first, resent = calls[-2][2]["params"], calls[-1][2]["params"]
    assert first["name"] == resent["name"] and first["arguments"] == resent["arguments"]


def test_his_decline_answers_dont_allow_and_she_says_so():
    button = Button("pending")
    client, calls = fake_google(lambda body: asks() if "inputResponses" not in body["params"] else result({}),
                                approvals=button)
    client.read("abc123")
    button.state = "declined"
    out = client.read("abc123")
    assert "declined" in out
    assert calls[-1][2]["params"]["inputResponses"]["approval_choice"]["content"]["approval_choice"] == "DENY_ONCE"


def test_an_unreadable_record_is_never_an_answer():
    button = Button("unknown")
    client, calls = fake_google(lambda body: asks(), approvals=button)
    client.search("in:inbox")
    client.search("in:inbox")
    assert all("inputResponses" not in c[2]["params"] for c in calls)


def test_mail_google_holds_back_is_never_said_as_no_mail():
    held = {"resultCountEstimate": "201", "omittedContent": {"omittedReasonCounts": [
        {"reason": "DATA_PROTECTION_POLICY", "omittedCount": 5}]}}
    client, _ = fake_google(lambda body: result(held))
    out = client.search("in:inbox")
    assert "held them back" in out and "No matching messages" not in out
    some = {"threads": [{"messages": [{"id": "abc123", "subject": "S"}]}], **held}
    client, _ = fake_google(lambda body: result(some))
    out = client.search("in:inbox")
    assert "id: abc123" in out and "held back 5 more" in out


def test_an_html_only_email_is_read_from_its_html():
    def handler(body):
        fmt = body["params"]["arguments"].get("messageFormat")
        if fmt == "PLAIN_TEXT":
            return result({"id": "abc123", "subject": "S", "sender": "a@b.c"})
        return result({"id": "abc123", "htmlBody": "<p>Hello <b>there</b></p><script>x()</script>"})
    client, calls = fake_google(handler)
    out = client.read("abc123")
    assert "Hello there" in out and "x()" not in out
    assert [c[2]["params"]["arguments"]["messageFormat"] for c in calls] == ["PLAIN_TEXT", "FULL_CONTENT"]


def test_a_draft_google_holds_is_honest():
    client, calls = fake_google(lambda body: asks())
    out = client.create("bob@example.com", "Hi", "b")
    assert out.startswith("Not drafted:") and "OK" in out and len(calls) == 1



# --- Codex on 423016e ----------------------------------------------------------------------------------------------

def test_his_button_promises_only_what_google_offers():
    button = Button("pending")
    answers = []

    def handler(body):
        if "inputResponses" in body["params"]:
            answers.append(body["params"]["inputResponses"]["approval_choice"]["content"]["approval_choice"])
            return result({"threads": []})
        return asks(choices=["ALLOW_ONCE", "DENY_ONCE"])
    client, calls = fake_google(handler, approvals=button)
    client.search("in:inbox")
    assert '"Allow once"' in button.requested[0][1]                     # no "always" on offer: the button says once
    button.state = "approved"
    client.search("in:inbox")
    assert answers == ["ALLOW_ONCE"]


def test_a_question_no_button_can_answer_is_reported_and_nothing_asked():
    button = Button("approved")
    client, calls = fake_google(lambda body: asks(choices=["ALLOW_RESOURCE_ALWAYS"]), approvals=button)
    out = client.search("in:inbox")
    assert "not in a form" in out and button.requested == []
    assert all("inputResponses" not in c[2]["params"] for c in calls)


def test_a_button_that_could_not_be_sent_is_said_so():
    class Broken(Button):
        def request(self, *a, **k):
            raise RuntimeError("db down")
    client, calls = fake_google(lambda body: asks(), approvals=Broken())
    out = client.search("in:inbox")
    assert "sending him the button failed" in out and "Approve button (Discord" not in out
    assert client.create("bob@example.com", "Hi", "b").startswith("Not drafted:")


def test_a_reply_with_no_payload_is_unreadable_not_empty():
    client, _ = fake_google(lambda body: httpx.Response(200, json={"jsonrpc": "2.0", "id": 1,
                                                                    "result": {"resultType": "complete"}}))
    out = client.search("in:inbox")
    assert "No matching messages" not in out and "could not be read" in out


# --- Codex on 97b1341 --------------------------------------------------------------------------------------------

def test_a_once_tap_is_used_when_the_fresh_question_offers_once_and_kept_when_it_does_not():
    button = Button("pending")
    state = {"offer": ["ALLOW_ONCE", "DENY_ONCE"], "answers": []}

    def handler(body):
        if "inputResponses" in body["params"]:
            state["answers"].append(body["params"]["inputResponses"]["approval_choice"]["content"]["approval_choice"])
            return result({"threads": []})
        return asks(choices=state["offer"])
    client, calls = fake_google(handler, approvals=button)
    client.search("in:inbox")                                         # button promises "Allow once"
    button.state = "approved"
    state["offer"] = ["ALLOW_TOOL_ALWAYS", "DENY_ONCE"]                 # no "once" on offer now
    assert "not in a form" in client.search("in:inbox") and state["answers"] == []
    assert "search_threads" in client._asked                          # his tap is kept, not spent
    state["offer"] = ["ALLOW_ONCE", "ALLOW_TOOL_ALWAYS", "DENY_ONCE"]   # both on offer: his promised answer goes
    client.search("in:inbox")
    assert state["answers"] == ["ALLOW_ONCE"] and "search_threads" not in client._asked


def test_google_asking_again_after_his_answer_is_said_so():
    button = Button("pending")
    client, calls = fake_google(lambda body: asks(), approvals=button)
    client.search("in:inbox")
    button.state = "approved"
    out = client.search("in:inbox")
    assert "his answer went to Google" in out and "Nothing was answered" not in out
    assert any("inputResponses" in c[2]["params"] for c in calls)
