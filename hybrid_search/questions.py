"""Test questions with the document that should be found for each one.

Add questions that went wrong for you, and keep the ones that fail: removing them only makes the score look better.
"""

from typing import NamedTuple


class TestQuestion(NamedTuple):
    question: str
    expected: str  # the source of the right document
    kind: str      # used to see which kind of question each search is good at


QUESTIONS: list[TestQuestion] = [
    # exact: codes, names and numbers that are in the text
    TestQuestion("ERR-4012", "err-4012", "exact"),
    TestQuestion("4013", "err-4013", "exact"),
    TestQuestion("What is error 4021?", "err-4021", "exact"),
    TestQuestion("err 5030", "err-5030", "exact"),
    TestQuestion("G7", "forge-g7", "exact"),
    TestQuestion("X200", "nimbus-x200", "exact"),
    TestQuestion("240 Hz", "forge-g7", "exact"),
    TestQuestion("15:00", "express-delivery", "exact"),
    TestQuestion("Which laptop has 32 GB of ram?", "nimbus-x210", "exact"),
    TestQuestion("CarePlus", "careplus", "exact"),

    # meaning: asked in other words than the text uses
    TestQuestion("Can I get my money back?", "refunds", "meaning"),
    TestQuestion("When can I call you?", "support-hours", "meaning"),
    TestQuestion("My laptop is dead", "no-power", "meaning"),
    TestQuestion("I spilled coffee on my laptop, am I covered?", "careplus", "meaning"),
    TestQuestion("computer for playing games", "forge-g7", "meaning"),
    TestQuestion("I can't log in anymore", "reset-password", "meaning"),
    TestQuestion("I changed my mind, stop my purchase before it ships", "cancel-order", "meaning"),
    TestQuestion("Is there a price reduction for university?", "education-discount", "meaning"),
    TestQuestion("The keyboard broke by itself after a year", "warranty", "meaning"),
    TestQuestion("Can I swap it for another one?", "exchanges", "meaning"),

    # mixed: a full sentence with one or two important words in it
    TestQuestion("I got ERR-5030 when my card was charged", "err-5030", "mixed"),
    TestQuestion("Why do I see ERR-4012 when I try to pay?", "err-4012", "mixed"),
    TestQuestion("The site says 4021, should I pay again?", "err-4021", "mixed"),
    TestQuestion("How long does the battery of the X210 last?", "nimbus-x210", "mixed"),
    TestQuestion("Is the Forge G7 heavy to carry around?", "forge-g7", "mixed"),
    TestQuestion("Is the Pebble good enough for school?", "pebble-s1", "mixed"),
    TestQuestion("Can I turn my gift card into money?", "gift-cards", "mixed"),
    TestQuestion("What do you cost for next day shipping?", "express-delivery", "mixed"),
    TestQuestion("Do I pay for shipping on a 60 euro order?", "standard-delivery", "mixed"),
    TestQuestion("Does the warranty cover a cracked screen after a fall?", "warranty", "mixed"),

    # comparison: the answer needs several documents to be compared
    TestQuestion("Which one has the best ram?", "nimbus-x210", "comparison"),
    TestQuestion("lightest laptop", "nimbus-x200", "comparison"),
    TestQuestion("Which laptop has the longest battery life?", "nimbus-x200", "comparison"),
    TestQuestion("What is your heaviest laptop?", "forge-g7", "comparison"),
    TestQuestion("Which laptop has the biggest screen?", "forge-g7", "comparison"),
    TestQuestion("What is the smallest laptop you have?", "pebble-s1", "comparison"),
]
