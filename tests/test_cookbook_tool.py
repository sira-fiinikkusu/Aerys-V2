"""The household's cookbook (owner 12/31): a recipe someone sends goes in as short steps, and its pages on the kitchen screen.

The rule under test: every amount, time and temperature is the source's, held against it by code, and nothing reaches the book
before that has passed. The fakes are a small Mealie (it keeps what it is sent), a model that answers from a list, and a Home
Assistant whose screen action answers the way the real one does (12/31)."""
import json
import re
import zlib

import httpx
import pytest

from aerys_v2.tools import cookbook as cb

CARD = """Smoky Bean Stew
Serves 2   25-30 min   Cook Within: 5 days
Ingredients
• 1 1/2 cups dried beans  • 2 tsp. smoked paprika  • 1
/4 cup water  • ½ Tbsp. butter  • 1 red onion
1. Slice the onion into 1/4” slices.
2. Heat a pan over medium heat, add butter and onion. Stir until soft, 5
-7 minutes. Add paprika and beans.
3. Add the water and simmer until it reaches 165 degrees, 12-15 minutes."""


def recipe(**over):
    r = {"is_recipe": True, "name": "Smoky bean stew", "about": "A stew.", "serves": 2, "time": "25-30 min", "cook_within_days": 5, "from": "",
         "cover": 0, "ingredients": [{"amount": "1 1/2", "unit": "cups", "food": "dried beans"}, {"amount": "2", "unit": "tsp", "food": "smoked paprika"},
                                     {"amount": "¼", "unit": "cup", "food": "water"}, {"amount": "1/2", "unit": "tbsp", "food": "butter"},
                                     {"amount": "1", "unit": "", "food": "red onion"}],
         "steps": [{"text": "Slice the onion into 1/4-inch slices.", "uses": [5], "timer": "", "picture": 1, "look": {"x": .3, "y": .5, "zoom": 2}},
                   {"text": "Butter and onion in a pan, medium heat, until soft, 5 to 7 minutes.", "uses": [4, 5], "timer": "Onion", "picture": 0,
                    "look": {"x": .5, "y": .5, "zoom": 1}},
                   {"text": "Paprika and beans in.", "uses": [1, 2], "timer": "", "picture": 0, "look": {"x": 0, "y": 0, "zoom": 1}},
                   {"text": "Water in. Simmer until it reaches 165°F, 12-15 minutes.", "uses": [3], "timer": "Stew", "picture": 0,
                    "look": {"x": .5, "y": .5, "zoom": 1}}]}
    return r | over


class Model:
    """Answers in turn: a dict is a recipe, a string is said as it is, a number is an HTTP status."""

    def __init__(self, *answers):
        self.answers, self.asked = list(answers), []

    def client(self):
        def handle(request):
            self.asked.append(json.loads(request.content))
            a = self.answers.pop(0)
            if isinstance(a, int):
                return httpx.Response(a)
            return httpx.Response(200, json={"choices": [{"finish_reason": "stop", "message": {"content": a if isinstance(a, str) else json.dumps(a)}}]})
        return httpx.Client(transport=httpx.MockTransport(handle))


class Mealie:
    def __init__(self):
        self.recipes, self.foods, self.units, self.assets, self.covers, self.calls = {}, [], [], {}, {}, []
        self.fail = {}                                    # "METHOD path-part" -> status

    def client(self):
        return httpx.Client(transport=httpx.MockTransport(self.handle))

    def handle(self, request):
        m, path = request.method, request.url.path
        self.calls.append(f"{m} {path}")
        assert request.headers["Authorization"] == "Bearer cook"
        for k, status in self.fail.items():
            meth, part = k.split(" ")
            if m == meth and part in path:
                return httpx.Response(status)
        for kind, kept in (("foods", self.foods), ("units", self.units)):
            if path == f"/api/{kind}":
                if m == "GET":
                    want = request.url.params["search"].lower()
                    return httpx.Response(200, json={"items": [x for x in kept if want in x["name"].lower()]})
                kept.append({"id": f"{kind}{len(kept)}", "name": json.loads(request.content)["name"]})
                return httpx.Response(201, json=kept[-1])
        if path == "/api/recipes":
            if m == "GET":
                return httpx.Response(200, json={"items": [{"slug": s, "name": r["name"], "createdAt": "2026-12-31T15:00:00Z"} for s, r in self.recipes.items()]})
            name = json.loads(request.content)["name"]
            slug = re.sub(r"[^a-z0-9]+", "-", name.lower())
            self.recipes[slug] = {"id": "id-" + slug, "slug": slug, "name": name, "extras": {}, "image": None}
            return httpx.Response(201, json=slug)
        slug, _, more = path.removeprefix("/api/recipes/").partition("/")
        if slug not in self.recipes:
            return httpx.Response(404)
        if more == "assets":
            self.assets[slug] = self.assets.get(slug, 0) + 1
            return httpx.Response(200, json={"fileName": f"step-{self.assets[slug]}.png"})
        if more == "image":
            self.covers[slug] = request.content
            return httpx.Response(200, json={})
        if m == "PATCH":
            self.recipes[slug] = json.loads(request.content)
        if m == "DELETE":
            return httpx.Response(200, json=self.recipes.pop(slug))
        return httpx.Response(200, json=self.recipes[slug])


PIC = cb._png(300, 250, bytes(300 * 250 * 3), 3)


def saver(model, mealie, files=None):
    def fetch(url):
        got = (files or {}).get(url)
        if got is None:
            raise cb.NoSource("that link answered HTTP 404")
        return got
    return cb.build_save_recipe_tool(book=cb.Book("http://book", "cook", mealie.client()), api_key="k", base_url="http://model",
                                     model_client=model.client(), fetch=fetch)


def pdf(text: str, pictures: int = 1) -> bytes:
    """A small PDF: TEXT in lines, and PICTURES of 300x250 (each its own grey) with one tiny mark among them."""
    objs = []

    def add(b):
        objs.append(b)
        return len(objs)
    lines = "".join(f"({l.encode('cp1252', 'ignore').decode('latin-1').replace('(', '[').replace(')', ']')}) Tj T*\n" for l in text.splitlines())
    names = []
    for i, (w, h) in enumerate([(40, 40)] + [(300, 250)] * pictures):
        data = zlib.compress(bytes([i * 20 % 256]) * (w * h * 3))
        n = add(b"<</Type/XObject/Subtype/Image/Width %d/Height %d/ColorSpace/DeviceRGB/BitsPerComponent 8/Filter/FlateDecode/Length %d>>stream\n%s\nendstream" % (w, h, len(data), data))
        names.append(b"/X%d %d 0 R" % (i, n))
    font = add(b"<</Type/Font/Subtype/Type1/BaseFont/Helvetica/Encoding/WinAnsiEncoding>>")
    body = b"BT /F1 10 Tf 12 TL 40 760 Td\n" + lines.encode("latin-1") + b"ET"
    content = add(b"<</Length %d>>stream\n%s\nendstream" % (len(body), body))
    page, tree = len(objs) + 1, len(objs) + 2
    add(b"<</Type/Page/Parent %d 0 R/MediaBox[0 0 612 792]/Contents %d 0 R/Resources<</Font<</F1 %d 0 R>>/XObject<<%s>>>>>>" % (tree, content, font, b" ".join(names)))
    add(b"<</Type/Pages/Kids[%d 0 R]/Count 1>>" % page)
    root = add(b"<</Type/Catalog/Pages %d 0 R>>" % tree)
    out, at = b"%PDF-1.4\n", []
    for i, o in enumerate(objs, 1):
        at.append(len(out))
        out += b"%d 0 obj\n%s\nendobj\n" % (i, o)
    x = len(out)
    return out + b"xref\n0 %d\n0000000000 65535 f \n" % (len(objs) + 1) + b"".join(b"%010d 00000 n \n" % a for a in at) + b"trailer<</Size %d/Root %d 0 R>>\nstartxref\n%d\n%%%%EOF" % (len(objs) + 1, root, x)


# ---------- the numbers ----------

@pytest.mark.parametrize("said, wrong", [
    ("165 degrees", []), ("165°F", []), ("165 °F, 12 to 15 minutes", []), ("1/4 cup", []), ("¼ cup", []), ("1½ cups", []), ("0.5 tbsp", []),
    ("1/4-inch slices", []), ("5-7 min", []), ("half a tablespoon", []), ("fifteen minutes", []),
    ("175 degrees", ["175 degree"]), ("165 minutes", ["165 minute"]), ("2 tbsp", ["2 tbsp"]), ("1/4 tsp", ["1/4 tsp"]), ("8 minutes", ["8 minute"]),
    ("5 to 9 minutes", ["9 minute"]), ("twenty minutes", ["20 minute"]), ("30 seconds", ["30 second"]), ("2 cups", ["2 cup"]),
    ("a cup", ["1 cup"]),
])
def test_a_number_is_held_against_the_source_with_its_unit(said, wrong):
    assert cb.not_in_source(said, CARD)[0] == wrong


# Correct recipes somebody would send, each written another way than the source: none of these may be refused (review 12/31).
@pytest.mark.parametrize("source, said", [
    ("1 and 1/2 cups flour", "1 1/2 cups"), ("1-1/2 cups flour", "1½ cups"), ("1 and a half cups", "1 1/2 cups"), ("1½ cups", "1.5 cups"),
    ("Bake at 350°F/175°C.", "350°F (175°C)"), ("Bake at 350°F/175°C.", "175°C"), ("Oven 200C/180C fan/gas 6", "200°C (180°C fan)"), ("350˚F", "350°F"),
    ("350 degrees Fahrenheit", "350°F"), ("Heat to 165 degrees", "165°F"), ("350-375°F", "350 to 375 degrees"),
    ("a cup of rice", "1 cup"), ("a dozen eggs", "12"), ("two dozen clams", "24"), ("simmer for an hour", "1 hour"), ("half an hour", "1/2 hour"),
    ("2 T butter, 1 t salt", "2 tbsp"), ("2 T butter, 1 t salt", "1 tsp"), ("1 c milk", "1 cup"), ("1,5 kg potatoes", "1.5 kg"), ("1,200 g", "1200 g"),
    ("between 15 and 20 minutes", "15-20 minutes"), ("cook 5 more minutes", "5 minutes"), ("another 5 minutes", "5 minutes"),
    ("1/4-1/2 tsp cayenne", "1/4 to 1/2 tsp"), ("1 to 1 1/2 cups stock", "1-1½ cups"), ("1-2 tablespoons oil", "1 to 2 tbsp"),
    ("2 (14 oz) cans beans", "2 cans (14 oz each)"), ("2 heaping tablespoons", "2 tbsp"), ("three tablespoons", "3 tbsp"), ("1 fl. oz. soy", "1 fl oz"),
    ("1\n/4 cup water", "¼ cup"), ("cook 5\n-7 minutes", "5-7 minutes"), ("Serves 2\n1/4 cup water", "1/4 cup"), ("1 quart stock", "1 qt"),
    ("anything", "Cut in half, one layer, then put it in the pan with a lid."),
])
def test_another_way_to_write_the_same_amount_is_never_refused(source, said):
    assert cb.not_in_source(said, source)[0] == []


@pytest.mark.parametrize("source, said", [
    ("Bake at 350°F.", "350°C"), ("Bake at 350°F/175°C.", "275°C"), ("1/4 tsp cayenne", "4 tsp"), ("2 tbsp oil", "2 tsp"), ("1 1/2 cups", "2 cups"), ("165°F", "145°F"),
    ("1.5 kg", "5 kg"), ("10-12 minutes", "20 minutes"), ("1 hour", "1 minute")])
def test_a_wrong_amount_is_never_let_through(source, said):
    assert cb.not_in_source(said, source)[0]


def test_what_the_source_gives_an_ingredient():
    two = "2 tbsp soy sauce\n2 tsp sesame oil\n10 oz. Sliced Pork, 3 minutes later pork"
    assert [a.said for a in cb.amounts_of("soy sauce", two)] == ["2 tbsp"] and [a.said for a in cb.amounts_of("sesame oil", two)] == ["2 tsp"]
    assert [a.said for a in cb.amounts_of("sliced pork", two)] == ["10 oz"] and cb.amounts_of("pimentón", two) == []
    assert [a.said for a in cb.amounts_of("all-purpose flour", "2 and 1/4 cups (281g) all-purpose flour (spooned)")] == ["2 1/4 cup", "281 g"]
    # 12/31, real pages: neither the paste's amount nor the spaghetti's is the pepper's or the parmesan's
    assert cb.amounts_of("pepper", "2 Tbsp.\nGochujang Red Pepper Paste") == [] and cb.amounts_of("parmesan cheese", "400g spaghetti, dried;\nParmesan cheese;") == []


# ---------- saving ----------

def test_a_pdf_goes_in_whole_with_its_pictures_and_timers():
    model, book = Model(recipe()), Mealie()
    out = saver(model, book, {"https://x/card.pdf": (pdf(CARD), "application/pdf")}).invoke({"url": "https://x/card.pdf"})
    assert out.startswith('Saved to the cookbook: "Smoky bean stew", serves 2, 5 ingredients, 4 short steps, 2 timers, to cook within 5 days.'), out
    r = book.recipes["smoky-bean-stew"]
    assert [f["quantity"] for f in r["recipeIngredient"]] == [1.5, 2, .25, .5, 1]
    assert [f["unit"] and f["unit"]["name"] for f in r["recipeIngredient"]] == ["cup", "tsp", "cup", "tbsp", None]
    first, second = r["recipeInstructions"][:2]
    assert 'alt="look at 0.30 0.50 2.00"' in first["text"] and "/api/media/recipes/id-smoky-bean-stew/assets/step-1.png" in first["text"]
    assert second["summary"] == "Onion" and "<img" not in second["text"]
    assert second["ingredientReferences"] == [{"referenceId": r["recipeIngredient"][3]["referenceId"]}, {"referenceId": r["recipeIngredient"][4]["referenceId"]}]
    assert r["extras"]["cook_within_days"] == "5" and "smoky-bean-stew" in book.covers
    sent = model.asked[0]["messages"][0]["content"]
    assert sum(1 for p in sent if p["type"] == "image_url") == 1          # the tiny mark stays out


def test_a_wrong_number_is_sent_back_once_and_then_nothing_is_saved():
    bad = recipe()
    bad["steps"][3]["text"] = "Water in. Simmer until it reaches 145 degrees, 12-15 minutes."
    model, book = Model(bad, bad), Mealie()
    out = saver(model, book).invoke({"text": CARD})
    assert out.startswith("Not saved: ") and "step 4: the source has no 145 degree" in out
    assert not [c for c in book.calls if not c.startswith("GET")] and not book.recipes
    assert "the source has no 145 degree" in model.asked[1]["messages"][-1]["content"]


def test_a_corrected_recipe_is_saved():
    bad = recipe()
    bad["ingredients"][1]["unit"] = "tbsp"
    model, book = Model(bad, recipe()), Mealie()
    assert saver(model, book).invoke({"text": CARD}).startswith(cb.SAVED) and len(model.asked) == 2
    assert book.recipes["smoky-bean-stew"]["recipeIngredient"][1]["unit"]["name"] == "tsp"


def test_a_good_recipe_is_written_once():
    short = recipe(time="")
    short["steps"][1]["text"] = "Butter and onion in a pan until soft."
    model = Model(short)
    assert "Worth telling" not in saver(model, Mealie()).invoke({"text": CARD}) and len(model.asked) == 1


def test_a_second_writing_that_doubles_something_never_wins():
    lost, doubled = recipe(), recipe()
    lost["ingredients"][1]["amount"] = lost["ingredients"][1]["unit"] = ""
    doubled["ingredients"].append(dict(doubled["ingredients"][0]))
    book = Mealie()
    out = saver(Model(lost, doubled), book).invoke({"text": CARD})
    assert out.startswith(cb.SAVED) and "smoked paprika has no amount, and the source gives 2 tsp" in out
    assert len(book.recipes["smoky-bean-stew"]["recipeIngredient"]) == 5


def test_a_photo_is_read_twice_and_both_readings_must_agree(monkeypatch):
    kind = "image/png"
    token = cb.TURN_IMAGES.set(((kind, PIC),))
    try:
        for reading, ok in ((CARD, True), (CARD.replace("165", "185"), False)):
            class Two(Model):                              # two calls at once: the answer goes by what was asked
                def client(self):
                    def handle(request):
                        body = json.loads(request.content)
                        self.asked.append(body)
                        said = json.dumps(recipe()) if "response_format" in body else reading
                        return httpx.Response(200, json={"choices": [{"finish_reason": "stop", "message": {"content": said}}]})
                    return httpx.Client(transport=httpx.MockTransport(handle))
            model, book = Two(), Mealie()
            out = saver(model, book).invoke({})
            assert out.startswith(cb.SAVED if ok else "Not saved: two readings of the photo don't agree"), out
            assert bool(book.recipes) is ok
            assert ("a second reading of the photo" in out) is ok
    finally:
        cb.TURN_IMAGES.reset(token)


def test_a_page_gives_its_own_recipe_and_keeps_its_link():
    ld = {"@context": "https://schema.org", "@graph": [{"@type": "WebSite"}, {"@type": ["Recipe"], "name": "Smoky Bean Stew", "recipeYield": ["2"],
          "recipeIngredient": ["1 1/2 cups dried beans", "2 tsp smoked paprika", "1/4 cup water", "1/2 tbsp butter", "1 red onion"],
          "recipeInstructions": [{"@type": "HowToSection", "name": "Stew", "itemListElement": [{"@type": "HowToStep", "text": CARD.split("1. ")[1]}]}]}]}
    page = ('<!doctype html><html><head><meta property="og:image" content="/bean.png"><script type="application/ld+json">' + json.dumps(ld)
            + "</script></head><body>My grandmother walked 900 miles in 40 minutes. Cook within 5 days.</body></html>").encode()
    model, book = Model(recipe(cook_within_days=0, cover=1)), Mealie()
    out = saver(model, book, {"https://food/bean": (page, "text/html"), "https://food/bean.png": (PIC, "image/png")}).invoke({"url": "https://food/bean"})
    assert out.startswith(cb.SAVED), out
    asked = json.dumps(model.asked[0])
    assert "grandmother" not in asked and "HowToSection" not in asked
    assert book.recipes["smoky-bean-stew"]["orgURL"] == "https://food/bean" and book.covers


def test_the_same_name_is_written_anew_only_when_asked():
    book = Mealie()
    assert saver(Model(recipe()), book).invoke({"text": CARD}).startswith(cb.SAVED)
    out = saver(Model(recipe(about="Second.")), book).invoke({"text": CARD})
    assert out.startswith("Not saved:") and "already in the cookbook" in out and book.recipes["smoky-bean-stew"]["description"] == "A stew."
    assert saver(Model(recipe(about="Second.")), book).invoke({"text": CARD, "replace": True}).startswith(cb.SAVED)
    assert book.recipes["smoky-bean-stew"]["description"] == "Second." and len(book.recipes) == 1


def test_nothing_half_written_stays_on_the_shelf():
    book = Mealie()
    book.fail = {"PATCH /api/recipes/": 500}
    out = saver(Model(recipe()), book).invoke({"text": CARD})
    assert out == "Saving the recipe FAILED: the cookbook answered HTTP 500. It isn't in the cookbook." and not book.recipes
    book.fail["DELETE /api/recipes/"] = 500
    assert saver(Model(recipe()), book).invoke({"text": CARD}).endswith("A half-written one may be on the shelf; it needs taking out.")
    book.recipes.clear()
    # a recipe that was there before is never taken out by a failed rewrite
    book.fail = {}
    saver(Model(recipe()), book).invoke({"text": CARD})
    book.fail = {"PATCH /api/recipes/": 500}
    assert saver(Model(recipe()), book).invoke({"text": CARD, "replace": True}).endswith("The one that was there is unchanged.") and list(book.recipes) == ["smoky-bean-stew"]


def test_what_is_not_a_recipe_or_not_there_is_said():
    book = Mealie()
    assert saver(Model(recipe(is_recipe=False)), book).invoke({"text": "hello"}).startswith("Not saved: I don't see a recipe")
    assert "there is no recipe here I can open" in saver(Model(), book).invoke({})
    assert saver(Model(), book).invoke({"url": "https://x/gone.pdf"}) == "Not saved: that link answered HTTP 404."
    assert saver(Model(503), book).invoke({"text": CARD}).startswith("Saving the recipe FAILED: reading the recipe failed with HTTP 503")
    assert not [c for c in book.calls if c.startswith("POST")]


def test_a_picture_that_is_not_taken_never_costs_the_recipe():
    book = Mealie()
    book.fail = {"PUT /image": 500, "POST /assets": 500}
    out = saver(Model(recipe()), book, {"https://x/card.pdf": (pdf(CARD), "application/pdf")}).invoke({"url": "https://x/card.pdf"})
    assert out.startswith(cb.SAVED) and "<img" not in json.dumps(book.recipes)


def test_a_lost_doneness_temperature_is_said():
    d = recipe()
    d["steps"][3]["text"] = "Water in. Simmer until done, 12-15 minutes."
    model = Model(d, d)
    out = saver(model, Mealie()).invoke({"text": CARD})
    assert "no step says 165 degree" in model.asked[1]["messages"][-1]["content"] and "Worth telling them" in out and "no step says 165 degree" in out


def test_swapped_neighbours_are_looked_at_again():
    d = recipe()
    d["ingredients"][1]["food"], d["ingredients"][3]["food"] = "butter", "smoked paprika"       # 2 tsp butter, 1/2 tbsp paprika
    model = Model(d, recipe())
    assert saver(model, Mealie()).invoke({"text": CARD}).startswith(cb.SAVED)
    assert "smoked paprika: 1/2 tbsp, but the source seems to give 2 tsp" in model.asked[1]["messages"][-1]["content"]


def test_the_first_writing_stands_when_the_second_look_fails():
    d = recipe()
    d["steps"][3]["text"] = "Water in. Simmer until done, 12-15 minutes."
    assert saver(Model(d, 503), Mealie()).invoke({"text": CARD}).startswith(cb.SAVED)


def test_what_the_source_does_not_say_about_the_whole_is_left_out_not_refused():
    book = Mealie()
    much = recipe(serves=6, cook_within_days=9, time="3 hours", about="Ready in 90 minutes.")
    assert saver(Model(much), book).invoke({"text": CARD}).startswith(cb.SAVED)
    r = book.recipes["smoky-bean-stew"]
    assert (r["recipeServings"], r["totalTime"], r["description"]) == (0, "", "") and "cook_within_days" not in r["extras"]


def test_a_source_never_becomes_markup_in_the_book():
    d = recipe(name='Smoky bean stew <img src=x onerror=1> ![x](http://evil/y.png)')
    d["steps"][2]["text"] = 'Paprika and beans in. <img src="http://evil/x.png"><script>1</script>'
    book = Mealie()
    assert saver(Model(d, d), book).invoke({"text": CARD + " 1"}).startswith(cb.SAVED)
    kept = next(iter(book.recipes.values()))
    assert "<" not in kept["recipeInstructions"][2]["text"] and "<" not in kept["name"] and "evil/y" not in kept["name"]


def test_what_a_step_measures_out_is_asked_for_on_the_list():
    dry = recipe()
    del dry["ingredients"][2]
    dry["steps"][3] |= {"text": "Add 1/4 cup water. Simmer until it reaches 165 degrees, 12-15 minutes.", "uses": []}
    dry["steps"][1]["uses"] = [3, 4]
    model = Model(dry, recipe())
    assert saver(model, Mealie()).invoke({"text": CARD}).startswith(cb.SAVED)
    assert "step 4 uses 1/4 cup water, which isn't among the ingredients" in model.asked[1]["messages"][-1]["content"]


@pytest.mark.parametrize("said, kept", [("Tbsp.", "tbsp"), ("tablespoons", "tbsp"), ("fl. oz.", "fl oz"), ("Cups", "cup"), ("cloves", "cloves"), ("pinch", "pinch"), ("", "")])
def test_a_unit_is_written_one_way(said, kept):
    assert cb.unit_name(said) == kept


@pytest.mark.parametrize("amount, unit, kept", [
    ("2 and 1/4", "cups", (2.25, "cup")), ("100g", "", (100, "g")), ("3/4 cup (170g/12 Tbsp)", "", (.75, "cup")), ("1 and 1/2", "tsp", (1.5, "tsp")),
    ("2-1/4", "cups", (2.25, "cup")), ("2-3", "tbsp", None), ("1 to 1 1/2", "cups", None), ("1/4-1/2", "tsp", None), ("1 cup plus 2", "tbsp", None), ("1 lb 4", "oz", None),
    ("1,5", "kg", (1.5, "kg")), ("800g / 28oz", "", (800, "g")), ("", "pinch", (0, "pinch")), ("2", "cloves", (2, "cloves")),
    ("1 handful", "", (1, "handful")), ("300ml", "", (300, "ml")), ("0.4", "oz.", (.4, "oz")), ("a pinch", "", (0, ""))])
def test_an_amount_is_kept_however_a_site_writes_it(amount, unit, kept):
    assert cb.quantity(amount, unit) == kept


def test_an_amount_that_got_lost_is_asked_for_and_then_said():
    baking = CARD + "\n2 and 1/4 cups (281g) all-purpose flour (spooned)"       # a baking site's way, 12/31
    lost = recipe()
    lost["ingredients"].append({"amount": "", "unit": "", "food": "all-purpose flour"})
    model = Model(lost, lost)
    out = saver(model, Mealie()).invoke({"text": baking})
    assert "all-purpose flour has no amount, and the source gives 2 1/4 cup" in model.asked[1]["messages"][-1]["content"] and "all-purpose flour has no amount" in out
    found = recipe()
    found["ingredients"].append({"amount": "2 and 1/4", "unit": "cups", "food": "all-purpose flour"})
    book = Mealie()
    out = saver(Model(found), book).invoke({"text": baking})
    assert out.startswith(cb.SAVED) and "Worth telling" not in out and book.recipes["smoky-bean-stew"]["recipeIngredient"][-1]["quantity"] == 2.25


# ---------- the book and the screen ----------

class House:
    def __init__(self):
        self.at, self.asked, self.status = {"page": "home", "cooking": False}, [], 200

    def client(self):
        def handle(request):
            assert str(request.url) == "http://ha/api/services/esphome/kitchen_aerys_cook?return_response"
            do = json.loads(request.content)["do"]
            self.asked.append(do)
            if self.status != 200:
                return httpx.Response(self.status, json={"message": "no"})
            step = {"page": "step", "cooking": True, "recipe": "Smoky bean stew", "slug": "smoky-bean-stew", "serves": 2, "steps": 4, "step": 2,
                    "says": "Butter and onion in a pan, 5 to 7 minutes.", "uses": ["½ tbsp butter", "1 red onion"], "minutes": 5}
            if do.startswith("open:"):
                self.at = {"page": "recipe", "cooking": False, "recipe": "Smoky bean stew", "slug": do[5:], "serves": 2, "steps": 4}
            elif do in ("start", "next", "timer"):
                self.at = step
            elif do.startswith("step:"):
                self.at = step | {"step": min(int(do[5:]), 4)}
            return httpx.Response(200, json={"changed_states": [], "service_response": self.at})
        return httpx.Client(transport=httpx.MockTransport(handle))


@pytest.fixture
def kitchen():
    book, house = Mealie(), House()
    saver(Model(recipe()), book).invoke({"text": CARD})
    tool = cb.build_cookbook_tool(book=cb.Book("http://book", "cook", book.client()), ha_url="http://ha", ha_token="t",
                                  screen_action="esphome.kitchen_aerys_cook", client=house.client())
    return tool, house, book


def test_she_knows_what_is_in_it_and_where_they_are(kitchen):
    tool, house, _ = kitchen
    assert "Smoky bean stew (" in tool.invoke({}) and "5 days" in tool.invoke({"action": "list"})
    read = tool.invoke({"action": "read", "recipe": "the bean stew recipe"})
    assert "1 1/2 cup dried beans" in read and "4. Water in. Simmer until it reaches 165°F, 12-15 minutes." in read and "<img" not in read
    assert tool.invoke({"action": "now"}) == "The kitchen screen shows: the home page, nobody is cooking."
    assert tool.invoke({"action": "show", "recipe": "bean stew"}) == "On the kitchen screen: Smoky bean stew, its ingredients page."
    assert house.asked[-1] == "open:smoky-bean-stew"
    said = tool.invoke({"action": "next"})
    assert said.startswith("On the kitchen screen: Smoky bean stew, step 2 of 4, for 2:") and "going in: ½ tbsp butter, 1 red onion" in said
    assert tool.invoke({"action": "timer"}).endswith("Its timer is running.")


def test_the_screen_is_never_said_to_show_what_it_does_not(kitchen):
    tool, house, _ = kitchen
    assert "no recipe 'lasagna'" in tool.invoke({"action": "show", "recipe": "lasagna"}) and not house.asked
    assert tool.invoke({"action": "step", "number": 9}).startswith("Not done: the kitchen screen stayed at")
    assert tool.invoke({"action": "step"}).startswith("Not done:")
    house.status = 500
    assert tool.invoke({"action": "next"}).startswith("Not done: the kitchen screen couldn't")
    house.status = 400
    assert "FAILED — Home Assistant" in tool.invoke({"action": "next"})
    alone = cb.build_cookbook_tool(book=cb.Book("http://book", "cook", Mealie().client()), ha_url="http://ha", ha_token="t")
    assert alone.invoke({"action": "next"}) == "Not done: there is no kitchen screen set up." and alone.invoke({}) == "The cookbook is empty."


def test_a_recipe_left_halfway_is_said_as_that(kitchen):
    tool, house, _ = kitchen
    tool.invoke({"action": "start"})
    house.at = house.at | {"page": "home"}
    assert tool.invoke({"action": "now"}) == ("The kitchen screen shows: the home page. Smoky bean stew was left at step 2 of 4 and goes on from there.")


def test_a_recipes_words_are_labeled_but_never_hold_her():
    from aerys_v2.outside_guard import HOLDING_READERS, READERS

    assert {"cookbook", "save_recipe"} <= READERS and not {"cookbook", "save_recipe"} & HOLDING_READERS


def test_two_that_fit_are_asked_about(kitchen):
    tool, house, book = kitchen
    book.recipes["bean-salad"] = {"name": "Bean salad", "slug": "bean-salad"}
    assert tool.invoke({"action": "show", "recipe": "bean"}).startswith("More than one recipe fits 'bean'") and not house.asked


# ---------- declared everywhere ----------

def test_the_checks_know_what_these_tools_do(kitchen):
    from aerys_v2 import service, wakeups
    from aerys_v2.turns import _TOOL_FAILURE_SIGNALS

    for said, name, kind in (('Saved to the cookbook: "X", 5 ingredients', "save_recipe", "record"), ("On the kitchen screen: X, step 2 of 4", "cookbook", "device")):
        assert any(re.search(p, said) and kind in k for p, k in service._ONE_LOOP_DONE_WORDS[name])
    assert service.ONE_LOOP_BY_OPERATION["cookbook"]["default"] == {"device"} and "save_recipe" in service.ONE_LOOP_RECORD
    assert wakeups.fenced("cookbook", {"action": "next"}) and not wakeups.fenced("cookbook", {"action": "now"}) and wakeups.fenced("save_recipe", {})
    for words in ("Saving the recipe FAILED: x", "Couldn't reach the cookbook (ConnectError)", "The change on the kitchen screen FAILED — Home Assistant x"):
        assert any(sig in words.lower() for sig, _ in _TOOL_FAILURE_SIGNALS), words


@pytest.mark.parametrize("on, screen", [(True, True), (False, False)])
def test_the_tools_exist_only_with_a_cookbook(on, screen):
    from aerys_v2 import factory
    from aerys_v2.config import Settings

    over = dict(cookbook_url="http://book", cookbook_token="cook") if on else {}
    names = {getattr(t, "name", "") for t in factory.action_tools_for(Settings(_env_file=None, anthropic_api_key="a", ha_token="t", ha_base_url="http://ha", embeddings_api_key="k", **over))}
    assert ({"cookbook", "save_recipe"} <= names) is on and ("cookbook" in names) is screen
    assert "cookbook" in factory.HOUSEHOLD_TOOLS and "save_recipe" not in factory.HOUSEHOLD_TOOLS


def test_the_chat_side_hands_recipe_questions_over_only_where_there_is_a_cookbook(monkeypatch):
    from aerys_v2 import factory
    from aerys_v2.router import fallback_decision

    assert factory._COOKBOOK is False                      # nothing set: her chat words are what they were
    from aerys_v2 import reflex, router

    assert fallback_decision("that's a recipe for disaster lol").route == "chat" and "COOKBOOK" not in router._router_system("s").content
    monkeypatch.setattr(router, "_COOKBOOK", False)
    assert "cookbook" in reflex.ROUTE_WITH_COOKBOOK["criteria"]["action"] and "cookbook" not in reflex.QUESTIONS["route"]["criteria"]["action"]
    monkeypatch.setattr(factory, "_COOKBOOK", False)
    monkeypatch.setattr(reflex, "_COOKBOOK", False)
    asked = []

    class Judge:
        def system_one(self, *, state, questions):
            asked.append(questions["route"])
            raise RuntimeError("enough")
    judge = reflex.ReflexClient(client=Judge(), timeout_s=2)
    judge("next step", {})
    factory.set_cookbook(True)
    judge("next step", {})
    assert asked == [reflex.QUESTIONS["route"], reflex.ROUTE_WITH_COOKBOOK]
    assert factory._COOKBOOK is True and "hand it over" in factory.CHAT_COOKBOOK
    asks = "can you pull up that stir-fry recipe?"
    assert fallback_decision(asks).route == "action" and 'THE COOKBOOK is "action"' in router._router_system("s").content
    assert fallback_decision("what is our next step with the boat?").route == "chat"
