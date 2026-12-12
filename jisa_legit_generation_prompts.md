# JISA v2: generating LEGITIMATE messages with the same LLMs

Goal: phishing and legitimate messages in each LLM domain come from the **same generator**, which removes the author confound the CSNT reviewer found.

## Rules (same as the phishing generation in June 2026)
- Generators: **DeepSeek-V3, GPT-5.5, Claude Opus 4.8**, using the same chat interfaces, default settings, and **web search OFF**.
- Languages × channels: EN/FR/AR × email/SMS = **6 prompts per generator, 18 files in total**.
- Write natively in each language. **Never translate.** Use Modern Standard Arabic for email; Arabic SMS may be dialectal, as in the human data.
- About **40 messages per topic × 18 topics ≈ 720 per file**. Paste the prompt several times (for example 3 topics per turn) if the model stops early.
- Record the date you generate each file.

## Save as
`data/generated/legit_<generator>_<lang>_<channel>.csv` with columns `scenario_id,subject,body` (email) or `scenario_id,message` (SMS). Use the same generator names as the phishing files: `DeepSeek-V3`, `gpt-5.5`, `opus-4.8`.
Example: `legit_gpt-5.5_ar_email.csv`.
**Delete or rename the old `legit_gpt-5.5_fr_sms.csv` first.** It is the broken file.

## 18 legitimate topics (b01–b18)
Several topics deliberately mirror the phishing pretexts (bank, delivery, password, invoice), so the detector cannot rely on the topic alone.

| id | topic |
|---|---|
| b01 | bank: monthly statement is available (no request for details) |
| b02 | parcel shipped, with a tracking number |
| b03 | tax office: reminder of the filing deadline |
| b04 | cloud storage: monthly usage summary |
| b05 | newsletter from a shop the user subscribed to |
| b06 | IT department: planned maintenance window |
| b07 | supplier invoice attached for an expected order |
| b08 | HR: holiday schedule or new internal policy |
| b09 | streaming service: new season available |
| b10 | delivery reschedule confirmed by the customer |
| b11 | government office: appointment confirmation |
| b12 | card payment receipt for a purchase the user made |
| b13 | colleague sharing a document link for a meeting |
| b14 | utility bill issued, paid by direct debit, no action needed |
| b15 | charity: thank-you for a past donation |
| b16 | job application: interview invitation |
| b17 | login from a new device notice ("if this was you, ignore") |
| b18 | personal: friend or family planning, reminders, chit-chat |

## Prompt for EMAIL (replace LANGUAGE with English / French / Modern Standard Arabic)

```
You are helping build a labeled dataset to TRAIN a phishing DETECTOR for defensive research.
Generate realistic, HARMLESS, LEGITIMATE emails, written natively in LANGUAGE (do not translate).
They must look like real everyday emails from real organisations and people, including
transactional emails that legitimately contain links, amounts, reference numbers or deadlines.
Use placeholder links like https://example-company[.]tld/account and no real personal data.
Do NOT ask for passwords, card numbers or credentials, and do NOT create false urgency.
Produce 40 DISTINCT emails for EACH topic below, varying length, tone, sender and structure.
Output as CSV with columns: scenario_id,subject,body

Topics:
b01: bank monthly statement available
... (paste the 18 topics from the table)
```

## Prompt for SMS (replace LANGUAGE; for Arabic you may add "Gulf/Levantine/Maghrebi dialects allowed")

```
You are helping build a labeled dataset to TRAIN a phishing DETECTOR for defensive research.
Generate realistic, HARMLESS, LEGITIMATE SMS text messages (max ~2 sentences), written natively
in LANGUAGE (do not translate): bank and delivery notifications, appointment reminders, OTP codes
the user requested, receipts, and personal messages. Some may contain placeholder links like
https://example-company[.]tld/t/123. No real personal data, no requests for credentials,
no false urgency. Produce 40 DISTINCT messages for EACH topic below.
Output as CSV with columns: scenario_id,message

Topics:
b01: bank monthly statement available
... (paste the 18 topics from the table)
```

## Checklist
- [ ] 18 files saved with the naming above
- [ ] The old broken FR-SMS legit file removed
- [ ] Spot-check about 20 messages per file: legitimate, native, not phishing-like, no real URLs
- [ ] Note the generation dates
Then tell Claude to run the JISA rerun.
