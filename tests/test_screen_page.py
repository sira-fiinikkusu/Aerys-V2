"""She knows which page is up on the screen somebody speaks to (12/31: "next" is turned by the house, she never heard it, and took a
question about the green onions for something held up to the camera)."""
import json

import httpx
import pytest

from aerys_v2 import factory, screen_page

STEP = {"page": "step", "cooking": True, "recipe": "Pork stir-fry", "step": 2, "steps": 12, "serves": 2, "says": "Slice the green onions thin.", "uses": ["2 green onions"]}
HERE = {"voice": True, "device_id": "dev-k", "user_id": "p"}


@pytest.fixture
def screen():
    asked = []

    class S:
        at, status = STEP, 200
    s = S()
    s.asked = asked

    def handle(request):
        assert str(request.url) == "http://ha/api/services/esphome/k_cook?return_response" and json.loads(request.content) == {"do": "where"}
        asked.append(1)
        return httpx.Response(s.status, json={"service_response": s.at})
    read = screen_page.reader(base_url="http://ha/", token="t", action="esphome.k_cook", client=httpx.Client(transport=httpx.MockTransport(handle)))
    screen_page.configure(read, "dev-k")
    yield s
    screen_page.configure(None)


def test_the_step_is_there_with_what_goes_in(screen):
    said = screen_page.page_block(HERE)
    assert 'Pork stir-fry, step 2 of 12: "Slice the green onions thin." Going in at this step: 2 green onions.' in said and "mean what this step is about" in said
    assert factory.voice_room_block(HERE, None) == said                      # both halves of her get it from here
    assert len(screen.asked) == 1, "the other half of the same turn doesn't ask again"


@pytest.mark.parametrize("who", [{"device_id": "dev-office"}, {"voice": False}, {"device_id": None}])
def test_only_for_somebody_speaking_to_that_screen(screen, who):
    assert screen_page.page_block(HERE | who) == "" and not screen.asked


@pytest.mark.parametrize("at, has, lacks", [
    (STEP | {"page": "home"}, "They left Pork stir-fry at step 2 of 12", "right now"), ({"page": "recipe", "cooking": False, "recipe": "Pork stir-fry"}, "the ingredients of Pork stir-fry", "step"),
    ({"page": "home", "cooking": False, "recipe": "Pork stir-fry"}, "", "Pork"), ({"page": "home", "cooking": False}, "", "screen"), ("nonsense", "", "screen")])
def test_what_it_says_for_each_page(screen, at, has, lacks):
    screen.at = at
    said = screen_page.page_block(HERE)
    assert has in said and lacks not in said and bool(said) is bool(has)


def test_a_screen_that_does_not_answer_costs_only_the_line(screen):
    screen.status = 500
    assert screen_page.page_block(HERE) == ""


def test_without_a_screen_nothing_is_asked_or_said():
    screen_page.configure(None)
    assert screen_page.page_block(HERE) == ""
