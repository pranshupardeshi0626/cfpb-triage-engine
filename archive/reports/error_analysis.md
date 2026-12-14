# Error Analysis: 50 Validation Mistakes (June 2026)

Generated from [phase4_50_mistakes.csv](phase4_50_mistakes.csv) (`seed=42`, TF-IDF + Balanced Logistic Regression with 5-fold OOF Temperature Scaling, $T=0.7226$).

## Executive Summary
- **29 of 50 (58%)** sampled validation errors had calibrated confidence `< 0.70` and would be **intercepted by the human-review queue** before auto-routing.
- **43 of 50 (86%)** contain `<REDACTED>` or `<DATE>` tokens.
- The dominant root cause is **genuine product overlap in modern fintech complaints** (multi-product neobanks/apps, FCRA disputes over collection accounts, and debt collection on underlying loans/cards), followed by **consumer label noise** and **ambiguous/redacted short narratives**.

---

## Breakdown by Root Cause (50 Inspected Mistakes)

### 1. Overlapping Categories (~30 / 50, ~60%)
Complaints legitimately span two CFPB product boundaries, and a bag-of-words model picks the competing product:
- **Fintech super-apps & bank transfers (`Checking or savings account` <-> `Money transfer...`, 12 cases)**:
  - Consumers use Cash App, PayPal, Current, or bank ACH/wire transfers inside checking accounts.
  - Examples: ID `23421414` (Cash App direct-deposit dispute labeled `Checking or savings account`, predicted `Money transfer...`, conf `0.8943`); ID `23688966` (PayPal account hold labeled `Checking...`, predicted `Money transfer...`, conf `0.9723`); ID `22983379` (USAA unauthorized electronic transfer labeled `Money transfer...`, predicted `Checking...`, conf `0.9626`).
- **Debt collection vs. Credit reporting (FCRA disputes, 6 cases)** & **Credit card vs. Credit reporting (2 cases)**:
  - Complaints cite FCRA §§ 611/623/1681c-2 to delete a collection account from Equifax/Experian/TransUnion. Because the text is dominated by credit-report dispute phrasing, TF-IDF predicts `Credit reporting...`.
  - Examples: ID `23058935`, `23052759`, `23263729`, `23241811`, `22792028` (true `Debt collection`, predicted `Credit reporting...`).
- **Debt collection on an underlying loan/card/mortgage (7 cases)**:
  - Disputes about Acima lease-to-own (`23654817`), Comenity card (`23298167`), NewRez mortgage (`23314841`), or Byte financing (`23548634`) that mention the underlying loan product heavily while filed under `Debt collection`.
- **Debit card / checking vs. Credit card disputes (8 cases)**:
  - E.g. ID `23145831` (MoneyLion debit dispute citing Regulation E `12 CFR 1005.11`, predicted `Credit card` at `0.4925`) and ID `23033297` (`Credit card` BofA fraud dispute predicted `Checking...` at `0.6003`).

### 2. Label Noise / Consumer Mis-Selection (~7 / 50, ~14%)
Consumers occasionally select the wrong `Product` dropdown when submitting to the CFPB:
- ID `23120822`: Text explicitly says *"within my checking account on Chime"*, filed under `Credit card`, predicted `Checking or savings account` (`0.9090`).
- ID `23042469`: Foreclosure sale complaint filed under `Debt or credit management`, predicted `Mortgage` (`0.9490`).
- ID `22797273` & `23709173`: Home-improvement solar loan (`EnerBank USA`) and paid-off `BMO` loan filed under `Mortgage`, predicted `Payday loan, title loan, personal loan, or advance loan` (`0.9116`, `0.9320`).
- ID `23262780`: Klarna Buy-Now-Pay-Later complaint filed under `Credit card`, predicted `Payday loan, title loan, personal loan, or advance loan` (`0.9298`).

### 3. Ambiguous / Underspecified Short Narratives (~6 / 50, ~12%)
Narratives lack product-identifying terms; **all 6 were caught by the `< 0.70` review queue**:
- ID `23312100`: *"I have already submitted my complaint via phone call with `<REDACTED>` and these are supporting documents."* (conf `0.2857`).
- ID `23487329`: *"i tried several times to dispute this account they have not provide me any proof this is my account"* (conf `0.3076`).
- ID `23712097`: *"I never recieved any type of information just the credit report"* (conf `0.3858`).
- ID `22902219`: *"I was not fully aware of the terms... It seemed predatory and led to a `<REDACTED>`"* (conf `0.2829`).

### 4. Redaction Masking Key Product Cues (~4 / 50, ~8%)
Although 43/50 contain redactions, in ~4 cases heavy redaction directly obscured the entity/account type (e.g., ID `23718558`: *"In `<REDACTED>` on the `<REDACTED>` day, `<REDACTED>` forced an unauthorized transaction..."*, conf `0.2868`; ID `23205347`: *"I have a closed `<REDACTED>` account..."*, conf `0.3425`).

### 5. Rare-Class Boundary Errors (~3 / 50, ~6%)
Minority classes (`Prepaid card` [1.46% of val] and `Debt or credit management` [0.95% of val]) get confused with `Credit card` / `Checking or savings account` / `Mortgage`:
- ID `23041365`: `Credit card` complaint about Current predicted as `Prepaid card` (`0.6121`).
- ID `23501133`: `Checking or savings account` complaint mentioning Cashapp card predicted as `Prepaid card` (`0.5532`).

---

## Actionable Recommendations
1. **Keep the `0.70` review threshold**: It intercepts **58%** of mistakes (including virtually all ambiguous/heavily redacted texts) while auto-routing **73.0%** of complaints at **90.57%** accuracy.
2. **Neobank & BNPL disambiguation**: Adding product-specific features or a full-data GPU transformer with longer context (`512` tokens) would help separate *Cash App / PayPal / Chime / Klarna* complaints and FCRA collection-vs-reporting disputes.
3. **Human-in-the-loop taxonomy alignment**: Work with routing ops to clarify ownership for fintech super-apps (e.g. Cash App checking vs money transfer) and fraud/scam complaints (where accuracy was **73.71%** and **36.63%** were routed to human review).
