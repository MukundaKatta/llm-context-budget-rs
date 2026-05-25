/*!
llm-context-budget: track and enforce context window budget.

```rust
use llm_context_budget::ContextBudget;

let mut budget = ContextBudget::new(8192);
budget.add_system(512);
budget.add_messages(2048);
assert!(budget.fits_response(1024));
assert!(!budget.fits_response(10000));
```
*/

use std::fmt;

/// Raised when budget is exceeded.
#[derive(Debug)]
pub struct BudgetExceeded {
    pub used: usize,
    pub requested: usize,
    pub limit: usize,
}

impl fmt::Display for BudgetExceeded {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "context budget exceeded: used={} requested={} limit={}", self.used, self.requested, self.limit)
    }
}

impl std::error::Error for BudgetExceeded {}

/// Tracks token usage against a context window limit.
#[derive(Debug, Clone)]
pub struct ContextBudget {
    limit: usize,
    system_tokens: usize,
    message_tokens: usize,
    tool_tokens: usize,
    /// Reserved headroom for response generation.
    response_reserve: usize,
}

impl ContextBudget {
    pub fn new(limit: usize) -> Self {
        Self { limit, system_tokens: 0, message_tokens: 0, tool_tokens: 0, response_reserve: 0 }
    }

    /// Set a reserve that must remain free for response generation.
    pub fn with_response_reserve(mut self, tokens: usize) -> Self {
        self.response_reserve = tokens;
        self
    }

    pub fn add_system(&mut self, tokens: usize) { self.system_tokens += tokens; }
    pub fn add_messages(&mut self, tokens: usize) { self.message_tokens += tokens; }
    pub fn add_tools(&mut self, tokens: usize) { self.tool_tokens += tokens; }

    /// Total tokens used (system + messages + tools).
    pub fn used(&self) -> usize {
        self.system_tokens + self.message_tokens + self.tool_tokens
    }

    /// Remaining tokens (limit minus used minus reserve).
    pub fn remaining(&self) -> usize {
        self.limit.saturating_sub(self.used() + self.response_reserve)
    }

    /// True if `response_tokens` fit within remaining budget.
    pub fn fits_response(&self, response_tokens: usize) -> bool {
        self.used() + self.response_reserve + response_tokens <= self.limit
    }

    /// Assert that `response_tokens` fit; return Err if not.
    pub fn check_response(&self, response_tokens: usize) -> Result<(), BudgetExceeded> {
        if self.fits_response(response_tokens) {
            Ok(())
        } else {
            Err(BudgetExceeded { used: self.used(), requested: response_tokens, limit: self.limit })
        }
    }

    /// Fraction of limit used [0.0, 1.0].
    pub fn fraction_used(&self) -> f64 {
        if self.limit == 0 { 1.0 } else { self.used() as f64 / self.limit as f64 }
    }

    pub fn limit(&self) -> usize { self.limit }
    pub fn system_tokens(&self) -> usize { self.system_tokens }
    pub fn message_tokens(&self) -> usize { self.message_tokens }
    pub fn tool_tokens(&self) -> usize { self.tool_tokens }
    pub fn response_reserve(&self) -> usize { self.response_reserve }

    /// Reset all token counts.
    pub fn reset(&mut self) {
        self.system_tokens = 0;
        self.message_tokens = 0;
        self.tool_tokens = 0;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn used_sum() {
        let mut b = ContextBudget::new(10000);
        b.add_system(100);
        b.add_messages(200);
        b.add_tools(50);
        assert_eq!(b.used(), 350);
    }

    #[test]
    fn remaining() {
        let mut b = ContextBudget::new(1000);
        b.add_messages(400);
        assert_eq!(b.remaining(), 600);
    }

    #[test]
    fn remaining_with_reserve() {
        let mut b = ContextBudget::new(1000).with_response_reserve(200);
        b.add_messages(400);
        assert_eq!(b.remaining(), 400);
    }

    #[test]
    fn fits_response_true() {
        let mut b = ContextBudget::new(1000);
        b.add_messages(500);
        assert!(b.fits_response(400));
    }

    #[test]
    fn fits_response_false() {
        let mut b = ContextBudget::new(1000);
        b.add_messages(900);
        assert!(!b.fits_response(200));
    }

    #[test]
    fn check_response_ok() {
        let mut b = ContextBudget::new(2000);
        b.add_messages(500);
        assert!(b.check_response(1000).is_ok());
    }

    #[test]
    fn check_response_err() {
        let mut b = ContextBudget::new(1000);
        b.add_messages(900);
        assert!(b.check_response(200).is_err());
    }

    #[test]
    fn error_display() {
        let e = BudgetExceeded { used: 900, requested: 200, limit: 1000 };
        assert!(e.to_string().contains("900"));
        assert!(e.to_string().contains("1000"));
    }

    #[test]
    fn fraction_used() {
        let mut b = ContextBudget::new(1000);
        b.add_messages(250);
        assert!((b.fraction_used() - 0.25).abs() < 1e-9);
    }

    #[test]
    fn zero_limit_fraction() {
        let b = ContextBudget::new(0);
        assert_eq!(b.fraction_used(), 1.0);
    }

    #[test]
    fn reset_clears_counts() {
        let mut b = ContextBudget::new(1000);
        b.add_system(100);
        b.add_messages(200);
        b.reset();
        assert_eq!(b.used(), 0);
    }

    #[test]
    fn getters() {
        let mut b = ContextBudget::new(8192).with_response_reserve(512);
        b.add_system(100);
        b.add_messages(300);
        b.add_tools(50);
        assert_eq!(b.limit(), 8192);
        assert_eq!(b.system_tokens(), 100);
        assert_eq!(b.message_tokens(), 300);
        assert_eq!(b.tool_tokens(), 50);
        assert_eq!(b.response_reserve(), 512);
    }

    #[test]
    fn fits_exactly_at_limit() {
        let mut b = ContextBudget::new(1000);
        b.add_messages(600);
        assert!(b.fits_response(400)); // 600+400=1000 exactly
    }

    #[test]
    fn overflow_saturates_remaining() {
        let mut b = ContextBudget::new(100);
        b.add_messages(200);
        assert_eq!(b.remaining(), 0);
    }

    #[test]
    fn clone_is_independent() {
        let mut b = ContextBudget::new(1000);
        b.add_messages(100);
        let mut b2 = b.clone();
        b2.add_messages(500);
        assert_eq!(b.message_tokens(), 100);
        assert_eq!(b2.message_tokens(), 600);
    }
}
