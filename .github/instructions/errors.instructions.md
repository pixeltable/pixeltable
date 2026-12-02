---
applyTo: "pixeltable/**,pixeltable_cli/**"
---

# Error messages

A coding agent that hits a Pixeltable error decides its next step from the message alone. In evals, agents ran
`pxt guide TOPIC` whenever a message suggested it, and never opened a docs URL. Write each user-facing message for
that reader.

## Structure

- First state what went wrong and which value or name caused it. Then state what to do next, in the imperative, with
  the API, argument or command to use: "Pass `if_exists='ignore'` to use the existing table."
- A message that lists the invalid input and the valid choices also tells the reader what to do.
- When a guide explains the error, or the right way to do the job, beyond what the message says, pass
  `guide='TOPIC'`. `str()` appends `See: pxt guide TOPIC` to the message; do not write that line, or a docs URL,
  into the text.
- The message gives the fix; the guide gives background, alternatives and edge cases.

## Accuracy

- Mention only APIs, arguments and commands that exist in this release; find each one in the code.
- Run the suggested fix: it must work for every input that reaches the raise site. If the fix depends on the case,
  give each case its own hint: for example, one for a table with a single primary key column, one for a composite key
  and one for a table without a key.
- If the obvious reaction destroys data, for example by dropping and recreating a table, mention the option that
  keeps it, such as `if_exists='ignore'`. If the fix itself drops data, say so.
- Describe the supported way of doing the job. A message never offers a workaround for a bug: file a ticket, and add
  a `Known issue (PXT-NNNN)` bullet with the workaround to the guide until the fix ships.
- If Pixeltable does not support the operation, say so, and mention the supported alternative if there is one.
- Use public terms: refer to the user's call, such as `update()` or `pxt schema update`, not to internal classes,
  plan nodes or private methods.
- Do not echo argument values that can contain a credential or a large object, such as strings, dicts and lists;
  give the argument's name and type instead. Table, column and path names are fine.
- Pass a provider's error message through unchanged; add a sentence only when the user can fix the cause, such as a
  missing API key.

## Mechanics

- When you catch a `pxt.Error` to report or re-raise it, build on `e.message` and keep `e.guide`: `str(e)` already
  contains the guide line. The CLI's `fail()` takes `guide=`.
- Setting `guide=` requires that guide to cover the case: update it in the same pull request.
- Test each branch of a hint with `pxt_raises(code, match=..., guide=...)`.

## Format

- Write full sentences in plain ASCII and in the present tense. Put code, arguments and values in backticks, and
  write function references with `()`.
