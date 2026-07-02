# Python Coding Standards (Sample Document)

These are the team's Python conventions. All new code is expected to follow
them; existing code is migrated opportunistically when a file is touched.

## Formatting

We use **ruff** as both linter and formatter. Run `ruff format .` and
`ruff check --fix .` before every commit. The maximum line length is
**100 characters** — not 79, not 120. The pre-commit hook enforces this,
so code that exceeds it will not merge.

Imports are grouped in three blocks separated by a blank line: standard
library, third-party, then local packages. Ruff's isort rules handle the
ordering automatically.

## Docstrings and Type Hints

Every public function, class, and module gets a docstring in
**Google style** (Args / Returns / Raises sections). One-line docstrings
are fine for trivial helpers. Type hints are **required on all public
function signatures**; internal helpers may omit them when the types are
obvious from context.

## Testing

We test with **pytest** exclusively — no unittest classes in new code.
The CI gate requires a minimum of **80 percent line coverage** on any
package touched by a pull request. Test files live next to the code they
test, named `test_<module>.py`. Use fixtures over setup functions, and
prefer `parametrize` to copy-pasted test bodies.

Slow tests (anything over one second) must be marked with
`@pytest.mark.slow` so the default test run stays fast.

## Branches and Commits

Branch names follow the pattern `feature/<ticket>-short-description` or
`fix/<ticket>-short-description`. Commit messages use the imperative
mood ("Add retry logic", not "Added retry logic") with a body explaining
*why* when the change isn't self-evident.

## Error Handling

Never use a bare `except:`. Catch the narrowest exception type that
covers the failure you actually expect. Custom exceptions inherit from a
single package-level base class so callers can catch the whole family.

Mutable default arguments (`def f(x, items=[])`) are banned — ruff flags
them, and the fix is the `None` sentinel pattern.

## Logging

Use **structlog** for all application logging. No `print()` statements
in library code. Log at `info` for state changes, `warning` for
recoverable oddities, and `error` only when a human should look at it.
Never log secrets, tokens, or full request bodies.
