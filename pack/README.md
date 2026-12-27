# Semantic pack: concepts

Ready-made concepts for text in Vertica. A concept is a list of example sentences: some that match, some that do not. The library
turns them into vectors with a small model and learns a rule from them. Good examples make a good function.

Version 0.3.0: 10 concepts for customer support, in English and Hebrew. The examples are synthetic examples written for this
project (MIT license).

**A concept is a starting point, not a finished filter.** Used alone on public data sets, the concepts of version 0.2.0 were poor: F1
mostly between 12 and 66 of 100, because they also match messages about neighbouring problems. What they are good for is finding the first rows to
mark in your own data, see [Use a concept](#use-a-concept).

| Concept | The customer ... |
|---|---|
| `churn_threat` | says or hints that they will leave |
| `payment_complaint` | complains about a charge, a bill or a payment |
| `refund_request` | wants money back, or was really charged twice for the same thing |
| `delivery_problem` | reports a late, lost, wrong or damaged delivery |
| `product_defect` | reports that something does not work |
| `praise` | is really satisfied, or says thanks for something done |
| `legal_threat` | threatens with a lawyer, a court or an authority |
| `request_for_human` | wants a person, a call or a manager |
| `account_access_problem` | cannot get into their account |
| `urgent_request` | needs action soon (level `high` or `medium`) |

The exact borders are in the first line of each file in `concepts/`. The file format is in [FORMAT.md](FORMAT.md).

## Install the concepts

After `make deploy`, in the top folder of the project:

```
scripts/install_concepts.sh              # one model is installed
scripts/install_concepts.sh e5-small     # several are installed: name one
```

It needs only bash and `vsql`, with the same environment variables as `make deploy`. It embeds the examples with the installed model, learns one
rule per concept, and keeps the rules in the table `vai.concept_rules (concept, version, model, rule)`. This takes a few seconds.

Run it again after a change of the pack, or for another model. It replaces the rules with the same concept and the same model, and
leaves all other rows alone. So keep your own rules in your own table, or give them other names.

Other users need `GRANT USAGE ON SCHEMA vai`, `GRANT EXECUTE ON ALL FUNCTIONS IN SCHEMA vai` and `GRANT SELECT ON vai.concept_rules`.

## Use a concept

The example has a table `tickets (id INT, body VARCHAR(4000))` and looks for legal threats. Make the vectors once:

```sql
CREATE TABLE ticket_vec AS SELECT vai.embed_rows(id, body) OVER (PARTITION BEST) FROM tickets;
CREATE TABLE ticket_marks (id INT, label BOOLEAN);
CREATE TABLE my_rules (name VARCHAR(100), rule VARCHAR(65000));
```

**1. The rule of the concept gives every row a score, and `vai.suggest` names the first 20 rows to mark.** Half of them have the highest
score, the other half are random.

```sql
SELECT s.id, s.reason, t.body
FROM (SELECT vai.suggest(id, score USING PARAMETERS n = 20, first = true) OVER ()
      FROM (SELECT id, vai.predict(vec, rule) AS score FROM ticket_vec CROSS JOIN vai.concept_rules
            WHERE concept = 'legal_threat' AND model = 'e5-small') p) s
JOIN tickets t ON t.id = s.id;
```

**2. Read these rows and mark them** with your own idea of the question. Yours counts, not the one of the pack.

```sql
INSERT INTO ticket_marks VALUES (17, TRUE);
INSERT INTO ticket_marks VALUES (42, FALSE);    -- and so on, all 20 rows
COMMIT;
```

**3. Learn your own rule from the marked rows, and use it.** `learn` needs rows with both answers. If all 20 have the same one, run step 1
again without the marked rows.

```sql
INSERT INTO my_rules SELECT 'legal', rule
FROM (SELECT vai.learn(vec, label USING PARAMETERS model = 'e5-small') OVER () FROM ticket_vec JOIN ticket_marks USING (id)) r;
COMMIT;

SELECT COUNT(*) FROM ticket_vec WHERE vai.matches(vec, (SELECT rule FROM my_rules WHERE name = 'legal'));
```

20 rows are only the first round. For the next ones use the score of your own rule, leave out `first`, and leave out the marked rows:

```sql
SELECT vai.suggest(id, score) OVER ()
FROM (SELECT id, vai.predict(vec, rule) AS score FROM ticket_vec CROSS JOIN my_rules
      WHERE name = 'legal' AND id NOT IN (SELECT id FROM ticket_marks)) p;
```

What the start is worth, measured on two public data sets with 10 questions (version 0.2.0, model `e5-small`, mean F1):

| First rows to mark chosen by | 50 marked rows | 200 marked rows |
|---|---|---|
| a one-line description of the question | 68.4 | 92.2 |
| the concept | 78.7 | 92.2 |

So a concept helps at the start, with few marked rows. With the model `minilm` it was 64.4 and 77.6 with 50 rows, 88.2 and 91.6 with 200. The gain was uneven
there: large for three questions where the description found almost nothing, and between -6 and +7 points for the other seven. There was no fitting data for `legal_threat`, `praise`, `request_for_human` and `urgent_request`.

Do not add the examples of the pack to your marked rows: the result was a little worse.

## Add or change a concept

1. Write the definition first: one sentence, what is included, what is not. If two people disagree about a case, put it in
   `open_borders` and avoid it in the examples.
2. Write at least 60 positive and 60 negative examples in English, and at least 20 + 20 in every other language.
3. Run the check and fix every error. Look at every warning.
4. Raise the version of the concept. Files that did not change keep theirs.
5. Run `scripts/install_concepts.sh` again.

### Rules for good examples

- Each example is something a real customer could write. No template with one word exchanged.
- Vary the length (two words to a paragraph), the tone, the spelling, the channel (email, chat, phone notes) and the industry.
- Include indirect wording. People often do not say "cancel"; they ask when the contract ends.
- Spend the most time on the hard negatives: the same words with another meaning ("How do I cancel one item in my order?"), solved
  cases ("I was going to cancel, but you fixed it"), and sarcasm.
- Use negation in both labels. Otherwise the model learns that "not" means no match.
- Keep both labels alike in length and style. Otherwise the model learns the style and not the meaning.
- When a text also fits another concept, name that concept in `also`. To borrow a text as a negative, copy it exactly and name its
  file in `source`. Do not borrow it if its `also` names your concept.
- When a text clearly fits two concepts, make it positive in both: write it in one file with `also`, and copy it to the other with
  `source`.
- Write each language the way its speakers write. Do not translate. In Hebrew texts use no Latin letters.
- Write the examples yourself. Do not copy from datasets, websites or reviews, and never use messages from real customers.
- No real people, companies, account numbers, phone numbers or email addresses.

### Run the check

Python 3.9 or later, no packages needed:

```
python3 check.py            # all concepts
python3 check.py --stats    # also a table of counts and lengths
python3 check.py concepts/praise.jsonl    # only messages that concern this file
```

It checks the format, the counts, the language, private data, borrowed texts, duplicates and near-duplicates in all files. The exit
code is 0 when there are no errors. It cannot judge the meaning: ask a second person to read the labels.
