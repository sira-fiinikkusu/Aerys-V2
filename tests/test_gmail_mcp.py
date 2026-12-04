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


def fake_google(handler):
    calls = []

    def respond(request):
        if request.url.host == 'oauth2.googleapis.com':
            return httpx.Response(200, json={'access_token': 'tok', 'expires_in': 3600})
        body = json.loads(request.content)
        calls.append((str(request.url), request.headers.get('authorization'), body))
        return handler(body)
    client = gd.GmailMcp(client_id='placeholder-client', client_secret=SecretStr('placeholder-secret'),
                         refresh_token=SecretStr('placeholder-refresh'), from_address='him@example.com',
                         transport=httpx.MockTransport(respond))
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


def test_search_reads_the_newest_message_of_each_thread_as_before():
    threads = {'threads': [{'id': 't1', 'messages': [
        {'id': 'm1', 'sender': 'old@example.com', 'subject': 'Re: plan', 'date': 'Mon', 'snippet': 'old'},
        {'id': 'm2', 'sender': 'Ann <ann@example.com>', 'subject': 'Re: plan', 'date': 'Tue', 'snippet': 'newest'}]}]}
    client, calls = fake_google(lambda body: result(threads))
    out = client.search('from:ann', max_results=50)
    assert out.startswith(gd.DATA_HEADER)
    assert 'id: m2\nFrom: Ann <ann@example.com>\nSubject: Re: plan\nDate: Tue\nSnippet: newest' in out
    assert calls[0][2]['params'] == {'name': 'search_threads', 'arguments': {'query': 'from:ann', 'pageSize': 10}}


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
