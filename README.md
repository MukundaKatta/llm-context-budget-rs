# llm-context-budget

Track and enforce a context window budget for LLM conversations.

`llm-context-budget` is a small, dependency-free Rust library that helps you
account for how many tokens an LLM request will consume and decide, before you
make the call, whether the response will fit inside the model's context window.
It separates usage into **system**, **message**, and **tool** token buckets and
lets you reserve headroom for the model's response.

## Features

- Track token usage across system prompt, conversation messages, and tool definitions.
- Reserve a fixed amount of headroom for response generation (`with_response_reserve`).
- Query remaining budget, fraction used, and whether a prospective response fits.
- Get either a boolean check (`fits_response`) or a `Result` with a descriptive
  `BudgetExceeded` error (`check_response`).
- Saturating arithmetic so over-budget states never underflow.
- Zero runtime dependencies.

## Installation

Add it to your `Cargo.toml`:

```toml
[dependencies]
llm-context-budget = "0.1"
```

## Usage

```rust
use llm_context_budget::ContextBudget;

// 8192-token window, reserving 1024 tokens for the response.
let mut budget = ContextBudget::new(8192).with_response_reserve(1024);

budget.add_system(512);    // system prompt
budget.add_messages(2048); // conversation history
budget.add_tools(256);     // tool/function schemas

println!("used: {}", budget.used());           // 2816
println!("remaining: {}", budget.remaining());  // 8192 - 2816 - 1024 = 4352
println!("fraction used: {:.2}", budget.fraction_used());

// Boolean check
assert!(budget.fits_response(1024));
assert!(!budget.fits_response(10000));

// Result-based check
match budget.check_response(4096) {
    Ok(()) => println!("response fits"),
    Err(e) => eprintln!("{e}"),
}

// Reuse the budget for the next turn.
budget.reset();
```

## API overview

| Method | Description |
| ------ | ----------- |
| `ContextBudget::new(limit)` | Create a budget with the given token limit. |
| `with_response_reserve(tokens)` | Reserve headroom for response generation (builder). |
| `add_system` / `add_messages` / `add_tools` | Add tokens to each bucket. |
| `used()` | Total tokens used (system + messages + tools). |
| `remaining()` | Tokens left after usage and reserve (saturating). |
| `fits_response(n)` | `true` if `n` response tokens fit within the limit. |
| `check_response(n)` | `Ok(())` or `Err(BudgetExceeded)`. |
| `fraction_used()` | Fraction of the limit used, in `[0.0, 1.0]`. |
| `reset()` | Clear all token counts (keeps limit and reserve). |

Token counts are supplied by the caller; this crate does not tokenize text
itself, so you can plug in whichever tokenizer matches your target model.

## Building and testing

```sh
cargo build
cargo test
```

## Tech stack

- Language: Rust (edition 2021)
- Dependencies: none (standard library only)

## License

MIT
