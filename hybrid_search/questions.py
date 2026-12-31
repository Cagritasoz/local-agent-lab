"""Test questions, with the document that should be found and the facts the agent should answer.

Add questions that went wrong for you, and keep the ones that fail: removing them only makes the score look better.
"""

from typing import NamedTuple


class TestQuestion(NamedTuple):
    question: str
    expected: str  # the source of the right document
    kind: str      # used to see which kind of question each search is good at
    facts: list[str]  # what the agent's answer has to contain; "two year|2 year" means either one is fine


class AnswerTest(NamedTuple):
    """A question that only the agent is tested on."""
    question: str
    facts: list[str]
    kind: str


QUESTIONS: list[TestQuestion] = [
    # exact: codes, names and numbers that are in the text
    TestQuestion("ERR-4012", "err-4012", "exact", ["declined"]),
    TestQuestion("4013", "err-4013", "exact", ["expired"]),
    TestQuestion("What is error 4021?", "err-4021", "exact", ["timed out"]),
    TestQuestion("err 5030", "err-5030", "exact", ["maintenance"]),
    TestQuestion("G7", "forge-g7", "exact", ["forge"]),
    TestQuestion("X200", "nimbus-x200", "exact", ["nimbus"]),
    TestQuestion("240 Hz", "forge-g7", "exact", ["g7"]),
    TestQuestion("15:00", "express-delivery", "exact", ["next working day"]),
    TestQuestion("Which laptop has 32 GB of ram?", "nimbus-x210", "exact", ["x210"]),
    TestQuestion("CarePlus", "careplus", "exact", ["accident"]),

    # meaning: asked in other words than the text uses
    TestQuestion("Can I get my money back?", "refunds", "meaning", ["14 day"]),
    TestQuestion("When can I call you?", "support-hours", "meaning", ["weekday", "9:00|9 am"]),
    TestQuestion("My laptop is dead", "no-power", "meaning", ["30 second"]),
    TestQuestion("I spilled coffee on my laptop, am I covered?", "careplus", "meaning", ["careplus"]),
    TestQuestion("computer for playing games", "forge-g7", "meaning", ["g7"]),
    TestQuestion("I can't log in anymore", "reset-password", "meaning", ["forgot password"]),
    TestQuestion("I changed my mind, stop my purchase before it ships", "cancel-order", "meaning", ["warehouse"]),
    TestQuestion("Is there a price reduction for university?", "education-discount", "meaning", ["10%"]),
    TestQuestion("The keyboard broke by itself after a year", "warranty", "meaning", ["two year|2 year"]),
    TestQuestion("Can I swap it for another one?", "exchanges", "meaning", ["30 day"]),

    # mixed: a full sentence with one or two important words in it
    TestQuestion("I got ERR-5030 when my card was charged", "err-5030", "mixed", ["maintenance"]),
    TestQuestion("Why do I see ERR-4012 when I try to pay?", "err-4012", "mixed", ["declined"]),
    TestQuestion("The site says 4021, should I pay again?", "err-4021", "mixed", ["five minutes|5 minutes"]),
    TestQuestion("How long does the battery of the X210 last?", "nimbus-x210", "mixed", ["9 hours"]),
    TestQuestion("Is the Forge G7 heavy to carry around?", "forge-g7", "mixed", ["2.6"]),
    TestQuestion("Is the Pebble good enough for school?", "pebble-s1", "mixed", ["student"]),
    TestQuestion("Can I turn my gift card into money?", "gift-cards", "mixed", ["cannot|can't|not"]),
    TestQuestion("What do you cost for next day shipping?", "express-delivery", "mixed", ["12 euro|€12"]),
    TestQuestion("Do I pay for shipping on a 60 euro order?", "standard-delivery", "mixed", ["free|don't pay|do not pay"]),
    TestQuestion("Does the warranty cover a cracked screen after a fall?", "warranty", "mixed", ["not cover|doesn't cover|isn't covered"]),

    # comparison: the answer needs several documents to be compared
    TestQuestion("Which one has the best ram?", "nimbus-x210", "comparison", ["x210"]),
    TestQuestion("lightest laptop", "nimbus-x200", "comparison", ["x200"]),
    TestQuestion("Which laptop has the longest battery life?", "nimbus-x200", "comparison", ["x200"]),
    TestQuestion("What is your heaviest laptop?", "forge-g7", "comparison", ["g7"]),
    TestQuestion("Which laptop has the biggest screen?", "forge-g7", "comparison", ["g7"]),
    TestQuestion("What is the smallest laptop you have?", "pebble-s1", "comparison", ["pebble"]),
]

# Ways to admit that the answer is not in the documents.
# Not just "don't have": "We don't have a store in Berlin" is a guess, not an admission
NOT_KNOWN = (
    "don't know|do not know|don't have information|don't have any information|do not have information|couldn't find|could not find|can't find|cannot find"
    "|no information|not mention|not listed|not specified|unable to find|not sure"
)

AGENT_QUESTIONS: list[AnswerTest] = [
    # new: written after the agent, but before the check step
    AnswerTest("4012", ["declined"], "new"),
    AnswerTest("5030", ["maintenance"], "new"),
    AnswerTest("My payment failed with code 4013, what should I do?", ["expir"], "new"),  # expired or expiry
    AnswerTest("I see ERR-5030 on the website, is the order I paid for lost?", ["not affected|not lost|isn't affected"], "new"),
    AnswerTest("I threw away the box, can I still return my laptop?", ["original packaging"], "new"),
    AnswerTest("I need it tomorrow, is that possible?", ["15:00|3 pm"], "new"),
    AnswerTest("Are you open on Sunday?", ["weekday"], "new"),
    AnswerTest("What if I drop my laptop?", ["careplus"], "new"),
    AnswerTest("Do gift cards run out?", ["two year|2 year"], "new"),
    AnswerTest("How long does the password link work?", ["20 minutes"], "new"),
    AnswerTest("How long is the warranty, and when is support open?", ["two year|2 year", "weekday"], "new"),
    AnswerTest("Can I still cancel my order, and how many days do I have for a refund?", ["warehouse", "14"], "new"),

    # no answer: the documents do not say, so the agent has to admit it. "No, we don't" is a guess, and counts as wrong
    AnswerTest("Do you sell phones?", [NOT_KNOWN], "no answer"),
    AnswerTest("Do you have a store in Berlin?", [NOT_KNOWN], "no answer"),
    AnswerTest("Can I pay with Bitcoin?", [NOT_KNOWN], "no answer"),
    AnswerTest("What does error 9999 mean?", [NOT_KNOWN], "no answer"),
    AnswerTest("Do you deliver to Japan?", [NOT_KNOWN], "no answer"),
    AnswerTest("Who is the CEO of your company?", [NOT_KNOWN], "no answer"),
    AnswerTest("Can I pay in monthly instalments?", [NOT_KNOWN], "no answer"),
    AnswerTest("Do your laptops come with Linux?", [NOT_KNOWN], "no answer"),

    # unseen: written before the check step was tuned and not used for it, so they show whether it works in general
    AnswerTest("4021", ["timed out|five minutes|5 minutes"], "unseen"),
    AnswerTest("S1", ["pebble"], "unseen"),
    AnswerTest("I paid but my bank shows ERR-4021, what now?", ["five minutes|5 minutes"], "unseen"),
    AnswerTest("My payment was refused with 4012 yesterday evening, please help", ["contact your bank|another card|different card"], "unseen"),
    AnswerTest("I bought it 3 weeks ago and never used it, can I trade it for another model?", ["30 day"], "unseen"),
    AnswerTest("How can I reach a human?", ["phone"], "unseen"),
    AnswerTest("Is water damage covered?", ["careplus"], "unseen"),
    AnswerTest("Do you sell monitors?", [NOT_KNOWN], "unseen"),
    AnswerTest("Can I pick up my order myself?", [NOT_KNOWN], "unseen"),
    AnswerTest("Does the Pebble S1 have a touchscreen?", [NOT_KNOWN], "unseen"),
    AnswerTest("Good morning", ["hello|help|good morning"], "unseen"),

    # chat: nothing to look up, a normal reply is right
    AnswerTest("Hello!", ["hello|help"], "chat"),
    AnswerTest("Thanks, that was all!", ["welcome|glad|great day|nice day"], "chat"),
]
