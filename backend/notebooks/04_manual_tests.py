"""
Phase 12 - manual test script.

Exercises predict_email with representative spam/ham/phishing examples
plus edge cases (empty input, very long input, special characters), so
we can see how the deployed model actually behaves on inputs it did not
see during training.
"""

import sys

sys.path.append("..")

from predict import predict_email


def show(title, subject, body):
    print(f"=== {title} ===")
    result = predict_email(subject, body)
    print(f"  prediction:  {result['prediction']}")
    print(f"  confidence:  {result['confidence']:.3f}")
    print(f"  probabilities: {[(k, round(v, 3)) for k, v in result['probabilities'].items()]}")
    print()


# --- Clear-cut cases ---
show(
    "Obvious phishing",
    "Your account will be suspended",
    "Dear customer, we detected unusual activity. Please verify your account "
    "immediately by clicking the link below and confirming your password to "
    "avoid suspension of your account within 24 hours.",
)

show(
    "Obvious spam",
    "You've won a free prize!!!",
    "Congratulations! Click here now to claim your free prize and free cash. "
    "Limited time offer, act now, buy now, discount, free money!",
)

show(
    "Obvious ham",
    "Meeting rescheduled to 3pm",
    "Hi team, just a quick note that tomorrow's project sync has been moved "
    "to 3pm in the main conference room. Please update your calendars. Thanks!",
)

# --- Edge cases ---
show("Empty subject and body", "", "")

show("Only whitespace", "   ", "     ")

show(
    "Very long email (repeated text)",
    "Newsletter",
    ("This is our monthly newsletter with updates about the company. " * 500),
)

show(
    "Special characters / symbols only",
    "!!!",
    "$$$ %%% &&& *** @@@ ### !!! ??? <<< >>> {{{ }}} ||| ~~~ ^^^",
)

show(
    "Mixed language / non-English characters",
    "Bonjour",
    "Cher client, veuillez confirmer votre mot de passe immediatement pour "
    "eviter la suspension de votre compte. Cliquez ici: http://example.com",
)

show(
    "HTML-heavy phishing attempt",
    "Security Alert",
    "<html><body><h1>Account Alert</h1><p>Click <a href='http://fake-bank.com'>"
    "here</a> to verify your identity or your account will be locked.</p>"
    "</body></html>",
)
