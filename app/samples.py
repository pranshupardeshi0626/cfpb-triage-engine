"""Example complaints. The first three show the three possible outcomes."""

SAMPLES = {
    "Clear case: a debt already paid": (
        "A debt collector keeps calling me about a medical bill I already paid and refuses to "
        "send written proof of the debt."
    ),
    "Unclear case: money sent to the wrong person": (
        "I sent money to the wrong person from my account and the bank says it cannot get it "
        "back. Nobody will help me."
    ),
    "Risky case: identity theft": (
        "Someone opened a credit card in my name using identity theft and the bank ignored my "
        "dispute."
    ),
    "Credit card fee dispute": (
        "My credit card issuer charged $350 in annual fees I never agreed to and refused to open "
        "a billing dispute after I sent my statement."
    ),
    "Mortgage payment error": (
        "My mortgage servicer misapplied my monthly escrow payment and reported a late fee to "
        "the credit bureaus despite my on-time bank transfer."
    ),
}
OUTCOMES = list(SAMPLES)[:3]
