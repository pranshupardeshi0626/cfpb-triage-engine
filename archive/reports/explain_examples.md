# Explainability Worked Examples (Validation: June 2026)

Five real public CFPB validation narratives (`3` correct, `2` misclassified) with PII masked via `mask_pii()`.
Contributions equal `tfidf_weight(term) * class_coef(term)` for the predicted product.

## Example 1 (CORRECT) — Complaint `22753066` (`2026-06-01`)
- **True Product**: `Mortgage`
- **Predicted Product**: `Mortgage` | **Calibrated Confidence**: `0.9994` | **Route**: `Auto-Route`
- **Top Contributing Terms**: `mortgage` (+1.591), `escrow` (+0.748), `insurance` (+0.419), `my mortgage` (+0.199), `roundpoint` (+0.198)
- **Narrative Snippet (PII-masked)**: Per our last complaint, it was for the company to locate hazard insurance documentation that was provided to them in <DATE>. Conversation to get it found took place on <DATE> and spoke with XXXX. He stated they were going to remove the lender placed insurance now that they located the new insurance documentation they had implemented/not implemented. We had received 2 notices, 1...

## Example 2 (CORRECT) — Complaint `22752517` (`2026-06-01`)
- **True Product**: `Debt collection`
- **Predicted Product**: `Debt collection` | **Calibrated Confidence**: `0.9766` | **Route**: `Auto-Route`
- **Top Contributing Terms**: `collection` (+0.667), `debt` (+0.591), `debts` (+0.264), `collect` (+0.211), `to collect` (+0.198)
- **Narrative Snippet (PII-masked)**: <REDACTED> XXXX, TX <DATE> To Whom It May Concern, I am requesting validation of the alleged debts your companies are reporting and/or attempting to collect pursuant to the Fair Debt Collection Practices Act, <REDACTED> U.S.C. XXXX. I dispute these debts and request competent verification that I have a legal obligation to pay. The accounts are as follows : Capital <REDACTED> Co...

## Example 3 (CORRECT) — Complaint `22752519` (`2026-06-01`)
- **True Product**: `Credit card`
- **Predicted Product**: `Credit card` | **Calibrated Confidence**: `0.9417` | **Route**: `Auto-Route`
- **Top Contributing Terms**: `comenity` (+0.505), `interest` (+0.473), `promotional` (+0.256), `deferred interest` (+0.247), `interest charges` (+0.203)
- **Narrative Snippet (PII-masked)**: I opened an XXXXComenity financing account for dental treatment and enrolled in promotional financing. I consistently made monthly payments through autopay and believed the account was being responsibly managed. At the time the promotional financing period expired, approximately $4500.00 remained on the balance. On <DATE>, Comenity added approximately $6600.00 in retroactive de...

## Example 4 (WRONG) — Complaint `22752219` (`2026-06-01`)
- **True Product**: `Money transfer, virtual currency, or money service`
- **Predicted Product**: `Checking or savings account` | **Calibrated Confidence**: `0.6122` | **Route**: `Human Review Queue`
- **Top Contributing Terms**: `sofi` (+0.494), `account` (+0.270), `money` (+0.244), `frozen` (+0.187), `app` (+0.180)
- **Narrative Snippet (PII-masked)**: My SoFi investment account is frozen I cant see how my stocks are doing or how much money Ive put in. The account froze the day I got paid and put money on the app shortly after the app froze and I cant see how my investments are doing

## Example 5 (WRONG) — Complaint `22752418` (`2026-06-01`)
- **True Product**: `Debt collection`
- **Predicted Product**: `Credit reporting or other personal consumer reports` | **Calibrated Confidence**: `0.9270` | **Route**: `Auto-Route`
- **Top Contributing Terms**: `items` (+0.347), `late` (+0.288), `charge off` (+0.283), `accounts` (+0.240), `inaccurate` (+0.168)
- **Narrative Snippet (PII-masked)**: I am writing to dispute inaccurate late payments and charge-offs on my credit report. Pursuant to the Fair Credit Reporting Act ( FCRA ) and Florida Statute XXXX, which prohibits false information and deceptive credit practices, I request a full investigation of the following items. [ List specific accounts here : Creditor, Account Number, Date of Late Payment or Charge-Off ] T...
