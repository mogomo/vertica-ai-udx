# Concept file format

A concept is a question about a text with the answer yes or no, for example "does the customer threaten to leave?".
Each concept is one file, `concepts/<id>.jsonl`: JSON Lines, UTF-8, one flat JSON object per line, `\n` line ends, no byte
order mark. The first line describes the concept. Every other line is one example.

The pack stores texts, not vectors. Vectors from different models cannot be compared, so each system makes its own.

## First line: the concept

| Key | Type | Content |
|---|---|---|
| `type` | text | Always `concept` |
| `concept` | text | Id, the same as the file name: `a-z`, `0-9`, `_` |
| `version` | text | `major.minor.patch`. Raise it when examples or borders change |
| `industry` | text | For example `customer support` |
| `definition` | text | One sentence |
| `included` | list of texts | What counts as a match |
| `not_included` | list of texts | What looks close but is not a match |
| `open_borders` | list of texts | Cases with no final decision yet. A few examples touch them; their label is provisional. May be empty |
| `languages` | list of texts | Language codes, for example `["en", "he"]` |
| `license` | text | License of the examples |
| `origin` | text | Where the examples come from |

## Other lines: the examples

| Key | Type | Content |
|---|---|---|
| `type` | text | Always `example` |
| `concept` | text | Same id as in the first line, so that all files can be loaded into one table |
| `language` | text | `en`, `he`, ... |
| `label` | text | `positive` or `negative` |
| `kind` | text | See below |
| `level` | text, optional | `high` or `medium`, only on positives. See below |
| `text` | text | At most 1,000 characters |
| `also` | list of texts, optional | Other concepts that this text fits, or may fit |
| `source` | text, optional | The concept file this text was borrowed from |

| Kind | Label | Meaning |
|---|---|---|
| `typical` | positive | Says it directly |
| `indirect` | positive | Means it without saying it: "I am looking at other providers." |
| `negation` | both | A negation decides or could mislead: "I no longer see a reason to remain a customer." (positive), "I'm not leaving, I just want someone to explain this bill to me." (negative) |
| `hard_negative` | negative | Close to the border, or uses the same words: "How do I cancel one item in my order?" |
| `unrelated` | negative | About something else: a neutral question, or a text of another concept |

```json
{"type": "example", "concept": "refund_request", "language": "en", "label": "positive", "kind": "typical", "text": "I want my money back."}
```

## `level`

A concept may give its positive examples a level. In this version only `urgent_request` does. Both levels are positive: a yes/no
match ignores the level. If one positive example in a file has a level, all of them must have one.

| Level | Meaning in `urgent_request` |
|---|---|
| `high` | Danger or damage now, action needed within about a day, or a direct call for immediate action |
| `medium` | A deadline some days away, a general wish for speed, or any deadline used as a threat ("pay by Friday or I sue") |

## `also` and `source`

A text can fit several concepts: "Fix the app or lose me as a customer" is a churn threat and a product defect. `also` records
this. It is written with care but may not be complete, so do not use it as a full set of labels.

Files share texts through `source`:

- As a negative: about half of the negatives of a concept are examples of other concepts. A text is never borrowed as a negative
  by a concept that is named in its `also`.
- As a positive: a text that clearly fits two concepts is positive in both files. In its source it is positive, and its `also`
  names the second concept. Example: a login that fails because of a crash is an `account_access_problem` and a
  `product_defect`.

To count different texts, or to use all files together, skip the lines with `source`.

## Loading

- C++: read line by line. Parse the first line as the concept and the others as examples. Ignore keys you do not know.
- Vertica: `FJSONPARSER` matches keys to columns by name. The first line of each file becomes a row with an empty `text`; skip
  it with `type = 'example'`. `sql/concepts.sql` loads the files in this way:

```sql
CREATE TABLE concept_examples (
    "type" VARCHAR(20), concept VARCHAR(100), "language" VARCHAR(10), label VARCHAR(10),
    kind VARCHAR(20), "text" VARCHAR(4000), "source" VARCHAR(100)
);
COPY concept_examples FROM LOCAL 'pack/concepts/*.jsonl' PARSER FJSONPARSER(record_terminator = E'\n', suppress_warnings = 'true') ABORT ON ERROR;
```

Without `suppress_warnings` the parser warns about keys with no column, such as `level`, `also` and `definition`.

## Origin and license

All examples in this version are synthetic examples written for this project. They are not copied from a dataset, a website or a
review, and they are not messages from real customers. They name no real companies and hold no real names, account numbers, phone
numbers or email addresses. License: MIT.

Because the examples are synthetic, they may differ from the way your customers write. Test a concept on your own data before
you rely on it.
