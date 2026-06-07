# llm-context-budget

[![CI](https://github.com/MukundaKatta/llm-context-budget-rs/actions/workflows/ci.yml/badge.svg)](https://github.com/MukundaKatta/llm-context-budget-rs/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](#license)

Track and enforce a context-window **token budget** for LLM conversations — a
tiny, dependency-free Rust crate.

Every LLM request is bounded by a maximum number of tokens. When you build a
prompt from a system message, conversation history, and tool definitions, it is
easy to overshoot that limit and have the provider reject the request.
`llm-context-budget` keeps a running tally of the tokens you have committed and
lets you check, *before you send*, whether the model still has room to generate
its reply.

## Features

- **Zero dependencies** — pure integer arithmetic, cheap to call on every turn
  of an agent loop.
- **Separate buckets** for system prompt, conversation messages, and tool
  definitions, so you can see where the budget is being spent.
- **Response reserve** — carve out headroom that must stay free for the model's
  reply.
- **Saturating math** — never panics on overflow; over-budget states report
  zero remaining rather than underflowing.
- **`Clone`-able** for speculative "what if I add this message?" checks without
  mutating your live budget.

## Installation

Add the crate to your `Cargo.toml`:

```toml
[dependencies]
llm-context-budget = "0.1"
```

Or with the Cargo CLI:

```sh
cargo add llm-context-budget
```

## Usage

```rust
use llm_context_budget::ContextBudget;

// An 8K-token model, reserving 1K for the model's reply.
let mut budget = ContextBudget::new(8192).with_response_reserve(1024);

// Account for each part of the prompt (token counts come from your tokenizer).
budget.add_system(512);
budget.add_messages(2048);
budget.add_tools(256);

println!("used: {} / {}", budget.used(), budget.limit());
println!("remaining: {}", budget.remaining());
println!("{:.0}% of window consumed", budget.fraction_used() * 100.0);

// Will a 1000-token answer still fit alongside the reserve?
assert!(budget.fits_response(1000));
```

### Reacting to an over-budget prompt

`check_response` returns a typed error telling you exactly how many tokens to
free:

```rust
use llm_context_budget::ContextBudget;

let mut budget = ContextBudget::new(4096);
budget.add_messages(4000);

match budget.check_response(512) {
    Ok(()) => {
        // Safe to send the request.
    }
    Err(e) => {
        // 4000 + 512 - 4096 = 416 tokens too many — trim that much history.
        eprintln!("{e}");                 // "context budget exceeded: ... (over by 416)"
        eprintln!("trim {} tokens", e.over_by());
    }
}
```

### Speculative checks with `Clone`

```rust
use llm_context_budget::ContextBudget;

let mut budget = ContextBudget::new(1000);
budget.add_messages(600);

// "What if I appended 300 more tokens of history?" — without touching `budget`.
let mut speculative = budget.clone();
speculative.add_messages(300);
assert!(!speculative.fits_response(200));
assert!(budget.fits_response(200)); // original is unchanged
```

## API

### `ContextBudget`

| Method | Description |
| --- | --- |
| `new(limit)` | Create a budget for a `limit`-token context window. |
| `with_response_reserve(tokens)` | Builder: reserve headroom for the reply. |
| `add_system(tokens)` | Add tokens to the system-prompt bucket. |
| `add_messages(tokens)` | Add tokens to the conversation-messages bucket. |
| `add_tools(tokens)` | Add tokens to the tool-definitions bucket. |
| `used()` | Total committed tokens (system + messages + tools). |
| `remaining()` | Tokens left after `used` and the reserve (saturates at 0). |
| `fits_response(n)` | `true` if an `n`-token response fits. |
| `is_over_budget()` | `true` if committed tokens + reserve already exceed the limit. |
| `check_response(n)` | `Ok(())` or `Err(BudgetExceeded)`. |
| `fraction_used()` | Fraction of the limit used, `[0.0, 1.0]` (0-limit → `1.0`). |
| `reset()` | Zero all buckets, keeping `limit` and the reserve. |
| `limit()`, `system_tokens()`, `message_tokens()`, `tool_tokens()`, `response_reserve()` | Read accessors. |

### `BudgetExceeded`

Error type returned by `check_response`. Implements `std::error::Error` and
`Display`.

| Field / method | Description |
| --- | --- |
| `used` | Tokens already committed (including any reserve). |
| `requested` | Tokens requested for the response. |
| `limit` | The configured context-window limit. |
| `over_by()` | How many tokens over the limit the request is. |

## Development

```sh
cargo build
cargo test          # unit + integration + doc tests
cargo fmt --check
cargo clippy --all-targets -- -D warnings
```

## License

Licensed under the [MIT License](LICENSE).
