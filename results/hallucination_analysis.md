# Hallucination and error analysis

An AI assistant reviewed paired MTS-Dialog predictions on 21 December 2026. This is an AI-assisted documentation review. No clinician has validated the findings.

Of 200 outputs per model, 109 base and 197 fine-tuned notes passed the five-field JSON check. All three fine-tuned failures contained unterminated strings in the history field (`enc_5276e109fe5a`, `enc_9c120910f2b6`, `enc_3576be33d90f`). Reject incomplete notes before displaying them. The examples below show why readable notes also need source review.

## Review method

I compared claims with the dialogue, allowing paraphrases that preserved meaning. Cases 1–3 use the same random test rows for both models (Python `random.Random(42).sample(range(200), 3)` returned 163, 28 and 6). Cases 4–5 illustrate additional errors selected during inspection. These five cases cannot establish an error rate. Severity reflects the potential impact of copying the text into a record.

## 1. Symptom duration — enc_94a7b645e1ee

- **Dialogue** — “It's been about two years now on the right, and it just started in the left recently.”
- **Fine-tuned** — “She states that she has had bilateral hip pain for approximately two years.” The next sentence about recent left-sided onset conflicts with this timeline.
- **Base** — The chief complaint preserves the recent onset on the left, though the history uses a nested object where a string was required.
- **Moderate** — A reader could mistake a new symptom for a chronic one.

## 2. Follow-up after discharge — enc_97c6b13cf17a

- **Dialogue** — “Oh, we discharged her, she went home.”
- **Base** — “No follow-up required at this time.” The speakers never discuss follow-up.
- **Fine-tuned** — “Discharged.” This preserves the reported event without adding instructions.
- **High** — The invented instruction could be mistaken for a decision to forgo follow-up.

## 3. Imaging and sedation — enc_82d2caafe184

- **Dialogue** — “She was sedated with Ativan, correct?” and “The report showed what we believe to be free air under her right diaphragm.”
- **Base** — “Free air under the right diaphragm on chest X-ray suggests pneumothorax.” The model introduces a diagnosis and a management plan absent from the exchange.
- **Fine-tuned** — “She was given Ativan IV sedation because she was very agitated when we arrived.” Neither the route nor agitation appears in the dialogue.
- **High** — Both outputs could introduce false information into a handoff about diagnosis or medication administration.

## 4. Medication history — enc_eadf2df0c246

- **Dialogue** — “She takes one Aspirin a day along with her blood pressure and diabetes medicine.”
- **Fine-tuned** — “The patient is a 52-year-old Hispanic female who lives at home.” Age, ethnicity and residence are unsupported. The history mentions the medicines but the medications field says “Not mentioned in the conversation.”
- **Base** — Lists all three medicines but speculates about the reason for aspirin use.
- **High** — A reader relying on the medications field could miss the reported regimen.

## 5. Vaccination timing — enc_499b95179736

- **Dialogue** — “I got my flu shot this year, but I did not get the one for Pneumonia.”
- **Fine-tuned** — The plan says “Flu vaccine.” This puts a completed vaccination under future care and drops the second vaccine status.
- **Base** — “Recommend the pneumococcal vaccine to prevent pneumonia.” No speaker makes this recommendation.
- **Moderate** — Both notes blur the distinction between reported history and an agreed plan.

## Additional fine-tuned examples selected for the README

### Invented dose and frequency — enc_bf973e4af533

The patient says “No. I had to stop taking it. It gave me diarrhea.” The doctor names Prevacid. The prediction adds “20 mg q.d.” without any discussion of dose or schedule. The discontinuation is supported, but the invented regimen could be copied into a medication history.

### Invented symptom denial — enc_3eb77c57c3b7

The patient says “It went well. I was in for a follow up.” The prediction says “He denies any significant cardiac symptoms.” A positive account of a visit does not establish that a symptom review occurred. The note also assigns an unsupported age and sex.

## Review priorities

Check the source for every proposed action, medication route and diagnosis. Compare structured fields with the narrative for contradictions. Preserve uncertainty, laterality and timing. Track these errors separately from JSON validity and ROUGE-L.
