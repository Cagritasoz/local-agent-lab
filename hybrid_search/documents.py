"""Sample documents for a laptop shop.

Some are close to each other on purpose (similar error codes, similar laptops),
because that is where one kind of search alone starts to fail.
"""

from langchain_core.documents import Document

DOCUMENTS: list[Document] = [
    # Payment errors: almost the same meaning, only the code tells them apart
    Document(page_content="ERR-4012 means the bank declined the card. Contact your bank or pay with another card.", metadata={"source": "err-4012"}),
    Document(page_content="ERR-4013 means the card has expired. Update the expiry date or pay with another card.", metadata={"source": "err-4013"}),
    Document(page_content="ERR-4021 means the payment timed out. Wait five minutes before you try again, so you are not charged twice.", metadata={"source": "err-4021"}),
    Document(page_content="ERR-5030 means the shop's website is down for maintenance. Orders you already placed are not affected.", metadata={"source": "err-5030"}),

    # Laptops: similar descriptions, different model names and numbers
    Document(page_content="The Nimbus X200 is a 14-inch laptop with 16 GB of memory and a battery that lasts 12 hours. It weighs 1.2 kg.", metadata={"source": "nimbus-x200"}),
    Document(page_content="The Nimbus X210 is a 14-inch laptop with 32 GB of memory and a battery that lasts 9 hours. It weighs 1.4 kg.", metadata={"source": "nimbus-x210"}),
    Document(page_content="The Forge G7 is a 16-inch gaming laptop with a dedicated graphics card and a 240 Hz screen. It weighs 2.6 kg.", metadata={"source": "forge-g7"}),
    Document(page_content="The Pebble S1 is an 11-inch laptop for students. It is the cheapest model we sell.", metadata={"source": "pebble-s1"}),

    # Policies: often asked about in words the text does not use
    Document(page_content="Refunds are allowed within 14 days of purchase. The item must be in its original packaging.", metadata={"source": "refunds"}),
    Document(page_content="An item can be exchanged for a different model within 30 days if it has not been used.", metadata={"source": "exchanges"}),
    Document(page_content="Every laptop has a two-year warranty. It covers faulty parts, but not drops or liquid damage.", metadata={"source": "warranty"}),
    Document(page_content="CarePlus is an optional plan that covers accidents such as drops and spilled drinks for three years.", metadata={"source": "careplus"}),
    Document(page_content="Gift cards cannot be exchanged for cash and expire after two years.", metadata={"source": "gift-cards"}),
    Document(page_content="Students and teachers get 10% off with a valid school email address.", metadata={"source": "education-discount"}),

    # Orders and support
    Document(page_content="Standard delivery takes 3 to 5 working days and is free for orders over 50 euros.", metadata={"source": "standard-delivery"}),
    Document(page_content="Express delivery arrives the next working day if you order before 15:00. It costs 12 euros.", metadata={"source": "express-delivery"}),
    Document(page_content="An order can be cancelled free of charge until it leaves the warehouse.", metadata={"source": "cancel-order"}),
    Document(page_content="Support is open on weekdays from 09:00 to 18:00, by phone and chat.", metadata={"source": "support-hours"}),
    Document(page_content="If a laptop does not turn on, hold the power button for 30 seconds, then charge it for an hour.", metadata={"source": "no-power"}),
    Document(page_content="To reset a forgotten password, choose 'Forgot password' on the sign-in page. The link works for 20 minutes.", metadata={"source": "reset-password"}),
]
