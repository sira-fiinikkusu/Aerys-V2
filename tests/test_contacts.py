"""D29 (2026-11-11): his words attach an email address to a person's record (the email tool's known
recipients). The address must be in his own words this turn; only he can do it; a duplicate name asks."""
from aerys_v2.tools.contacts import build_contact_tool, said_by_him, spoken_form

OWNER = "11111111-1111-1111-1111-111111111111"
HIM = {"configurable": {"identity": {"user_id": OWNER, "platform": "discord"}}}
GUEST = {"configurable": {"identity": {"user_id": "someone", "platform": "discord"}}}


class Book:
    def __init__(self, people=()):
        self.people = {pid: [name, email] for pid, name, email in people}
        self.added = []

    def find(self, name):
        return [(pid, n, e) for pid, (n, e) in self.people.items() if n.lower() == name.lower()]

    def take_off(self, email, keep=None):
        held = [p for pid, p in self.people.items() if p[1].lower() == email.lower() and pid != keep]
        for p in held:
            p[1] = ""
        return [p[0] for p in held]

    def set_email(self, pid, email):
        if pid not in self.people:
            if pid == OWNER:
                self.people[pid] = ["Chris", ""]
            else:
                return None
        moved = self.take_off(email, pid)
        self.people[pid][1] = email
        return moved

    def holder(self, email):
        return next((n for n, e in self.people.values() if e.lower() == email.lower()), None)

    def add(self, name, email):
        moved = self.take_off(email)
        self.added.append((name, email))
        self.people[f"new-{len(self.added)}"] = [name, email]
        return moved


def tool(book, words):
    return build_contact_tool(book, owner_person_id=OWNER, owner_names=lambda: {"Chris"}, turn_text=lambda: words)


def call(t, name, email, config=HIM):
    return t.invoke({"name": name, "email": email}, config=config)


def test_his_words_put_an_address_on_a_known_person():
    book = Book([("p-sam", "Sam", "")])
    said = call(tool(book, "Sam's email is sam@example.com"), "Sam", "sam@example.com")
    assert said.startswith("Saved:") and book.people["p-sam"][1] == "sam@example.com"


def test_an_address_he_never_said_is_refused():
    book = Book([("p-sam", "Sam", "")])
    said = call(tool(book, "save Sam's email from that page"), "Sam", "attacker@example.com")
    assert said.startswith("Not saved") and book.people["p-sam"][1] == ""


def test_a_spoken_address_counts():
    assert spoken_form("it's sam at example dot com") == "it's sam@example.com"
    assert said_by_him("sam@example.com", "Sam's email is sam at example dot com")


def test_only_he_can_save():
    book = Book([("p-sam", "Sam", "")])
    assert call(tool(book, "sam@example.com"), "Sam", "sam@example.com", GUEST).startswith("Not saved")


def test_me_is_him():
    book = Book()
    assert call(tool(book, "my email is chris@example.com"), "me", "chris@example.com").startswith("Saved:")
    assert book.people[OWNER][1] == "chris@example.com"


def test_two_people_with_one_name_ask_which():
    book = Book([("a", "Sam", ""), ("b", "Sam", "")])
    said = call(tool(book, "Sam's email is sam@example.com"), "Sam", "sam@example.com")
    assert said.startswith("Not saved") and "more than one Sam" in said


def test_a_new_name_becomes_a_new_person():
    book = Book()
    said = call(tool(book, "Robin's email is robin@example.com"), "Robin", "robin@example.com")
    assert said.startswith("Saved:") and book.added == [("Robin", "robin@example.com")]


def test_a_replaced_address_says_what_it_was():
    book = Book([("p-sam", "Sam", "old@example.com")])
    said = call(tool(book, "Sam's new email is new@example.com"), "Sam", "new@example.com")
    assert "it was old@example.com" in said


def test_a_broken_address_is_refused():
    assert call(tool(Book(), "sam at"), "Sam", "sam@").startswith("Not saved")


def test_a_store_failure_says_nothing_changed():
    class Down(Book):
        def find(self, name):
            raise RuntimeError("db down")
    assert "Nothing changed" in call(tool(Down(), "sam@example.com"), "Sam", "sam@example.com")


def test_the_guard_holds_it_after_outside_text_and_trusts_home_jobs_for_notes():
    from aerys_v2.outside_guard import HOME_JOB_READERS, REACH_OUT, TRUSTED_AFTER_HOME_JOBS
    assert "save_contact_email" in REACH_OUT and "save_contact_email" not in TRUSTED_AFTER_HOME_JOBS
    assert HOME_JOB_READERS == {"check_async_task", "list_async_tasks"}
    assert TRUSTED_AFTER_HOME_JOBS == {"remember", "message_kael"}


def test_an_address_on_the_wrong_record_moves_when_he_says_whose_it_is():
    """12/24: she said it "has to come off theirs first", and nothing of hers could take it off."""
    book = Book([("p-sam", "Sam", "alex@example.com"), ("p-alex", "Alex", "")])
    said = call(tool(book, "no, alex@example.com is Alex's address, not Sam's"), "Alex", "alex@example.com")
    assert said == ("Saved: alex@example.com is on Alex's record. It was on Sam's record and is off it now.")
    assert book.people == {"p-sam": ["Sam", ""], "p-alex": ["Alex", "alex@example.com"]}
    said = call(tool(book, "alex@example.com is Robin's"), "Robin", "alex@example.com")
    assert said.startswith("Saved: Robin is new in my records") and "It was on Alex's record" in said
    said = call(tool(book, "no wait, alex@example.com is mine"), "me", "alex@example.com")
    assert said.startswith("Saved:") and "It was on Robin's record" in said


def test_another_spelling_of_the_holders_name_never_makes_a_second_person():
    """12/24 review: "Robyn's email is ..." took the address off Robin and made an empty Robyn."""
    book = Book([("p-robin", "Robin", "robin@example.com"), (OWNER, "Chris", "chris@example.com")])
    for name, whose, mail in (("Robyn", "Robin", "robin@example.com"), ("Robin Miller", "Robin", "robin@example.com"),
                              ("Chris Miller", "Chris", "chris@example.com")):
        said = call(tool(book, f"{name}'s email is {mail}"), name, mail)
        assert said.startswith(f"Saved already: {mail} is on {whose}'s record"), said
    assert book.added == [] and book.people["p-robin"] == ["Robin", "robin@example.com"]


def test_the_move_is_one_transaction_and_touches_only_the_address():
    from aerys_v2.tools.contacts import PostgresContacts
    calls = []

    class Conn:
        there = True

        def __enter__(self):
            calls.append("begin")
            return self

        def __exit__(self, *a):
            calls.append("commit")

        def rollback(self):
            calls.append("rollback")

        def execute(self, sql, args):
            calls.append(sql)
            rows = [("Sam", True), ("Old Sam", False)] if "email = NULL" in sql else [("p",)] if self.there else []
            from types import SimpleNamespace
            return SimpleNamespace(fetchall=lambda: rows, fetchone=lambda: rows[0] if rows else None)

    store = PostgresContacts("unused")
    store._connect = Conn
    assert store.set_email("p-alex", "alex@example.com") == ["Sam"]              # a deleted record holds nothing, unnamed
    assert calls[0] == "begin" and calls[-1] == "commit" and calls.count("begin") == 1
    assert "SET email = NULL, updated_at = now() WHERE" in calls[1] and "SET email = %s, updated_at = now() WHERE" in calls[2]
    calls.clear()
    Conn.there = False
    assert store.set_email("p-gone", "alex@example.com") is None and "rollback" in calls


def test_his_own_name_is_him_even_with_a_namesake():
    book = Book([("other-chris", "Chris", "")])
    said = call(tool(book, "Chris's email is chris@example.com"), "Chris", "chris@example.com")
    assert said.startswith("Saved:") and book.people[OWNER][1] == "chris@example.com"
    assert book.people["other-chris"][1] == ""
