"""Unit tests for get_user_message_from_chat_completions_request payload validation.

Covers the empty-`messages` case (issue #3381): an empty array must surface as a
clean 400 instead of an IndexError-driven 500, consistent with the other
malformed-payload validations in the helper.
"""

import pytest
from fastapi import HTTPException

from letta.server.rest_api.utils import get_user_message_from_chat_completions_request


def test_empty_messages_array_raises_400():
    with pytest.raises(HTTPException) as exc_info:
        get_user_message_from_chat_completions_request({"messages": []})
    assert exc_info.value.status_code == 400


def test_missing_messages_field_raises_400():
    with pytest.raises(HTTPException) as exc_info:
        get_user_message_from_chat_completions_request({})
    assert exc_info.value.status_code == 400


def test_non_iterable_messages_raises_400():
    with pytest.raises(HTTPException) as exc_info:
        get_user_message_from_chat_completions_request({"messages": 123})
    assert exc_info.value.status_code == 400


def test_last_message_not_user_raises_400():
    with pytest.raises(HTTPException) as exc_info:
        get_user_message_from_chat_completions_request({"messages": [{"role": "assistant", "content": "hi"}]})
    assert exc_info.value.status_code == 400


def test_valid_request_returns_last_user_message():
    result = get_user_message_from_chat_completions_request({"messages": [{"role": "user", "content": "hello"}]})
    assert len(result) == 1
    assert result[0].content[0].text == "hello"
