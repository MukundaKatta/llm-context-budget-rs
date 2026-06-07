//! `llm-context-budget`: track and enforce a context-window budget for LLM
//! conversations.
//!
//! Large language models accept a bounded number of tokens per request. When
//! you assemble a prompt out of a system message, conversation history, and
//! tool definitions, it is easy to overshoot that limit and have the request
//! rejected by the provider. [`ContextBudget`] keeps a running tally of the
//! tokens you have committed and lets you check, before you send, whether the
//! model still has room to generate its response.
//!
//! The crate has **no dependencies** and performs only integer arithmetic, so
//! it is cheap to call on every turn of an agent loop.
//!
//! # Quick start
//!
//! ```rust
//! use llm_context_budget::ContextBudget;
//!
//! // An 8K-token model, reserving 1K for the model's reply.
//! let mut budget = ContextBudget::new(8192).with_response_reserve(1024);
//! budget.add_system(512);
//! budget.add_messages(2048);
//! budget.add_tools(256);
//!
//! // Will a 1000-token answer still fit alongside the reserve?
//! assert!(budget.fits_response(1000));
//!
//! // A 10K-token answer clearly will not.
//! assert!(!budget.fits_response(10_000));
//! ```
//!
//! # Reacting to an over-budget prompt
//!
//! ```rust
//! use llm_context_budget::ContextBudget;
//!
//! let mut budget = ContextBudget::new(4096);
//! budget.add_messages(4000);
//!
//! match budget.check_response(512) {
//!     Ok(()) => { /* send the request */ }
//!     Err(e) => {
//!         // Trim `e.over_by()` tokens of history, then try again.
//!         assert_eq!(e.over_by(), 4000 + 512 - 4096);
//!     }
//! }
//! ```

#![warn(missing_docs)]

use std::fmt;

/// Error returned when a prospective response would not fit within the budget.
///
/// Produced by [`ContextBudget::check_response`]. The fields describe the state
/// at the moment the check failed so callers can report a helpful message or
/// decide how much history to trim.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BudgetExceeded {
    /// Tokens already committed (system + messages + tools).
    pub used: usize,
    /// Tokens requested for the response.
    pub requested: usize,
    /// The configured context-window limit.
    pub limit: usize,
}

impl BudgetExceeded {
    /// Number of tokens by which the request exceeds the limit.
    ///
    /// This is always at least `1` for an error value, and tells you how many
    /// tokens you would need to free (for example by trimming history) for the
    /// request to fit.
    pub fn over_by(&self) -> usize {
        (self.used + self.requested).saturating_sub(self.limit)
    }
}

impl fmt::Display for BudgetExceeded {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "context budget exceeded: used={} requested={} limit={} (over by {})",
            self.used,
            self.requested,
            self.limit,
            self.over_by()
        )
    }
}

impl std::error::Error for BudgetExceeded {}

/// Tracks token usage against a context-window limit.
///
/// Tokens are accumulated in three independent buckets — system prompt,
/// conversation messages, and tool definitions — so you can see where the
/// budget is being spent. An optional [`response_reserve`](Self::response_reserve)
/// carves out headroom that must remain free for the model's reply.
///
/// The struct is cheap to [`Clone`], which makes it easy to speculatively test
/// "what if I add this message?" without mutating your live budget.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ContextBudget {
    limit: usize,
    system_tokens: usize,
    message_tokens: usize,
    tool_tokens: usize,
    /// Reserved headroom for response generation.
    response_reserve: usize,
}

impl ContextBudget {
    /// Create a new budget for a context window of `limit` tokens.
    ///
    /// All buckets start at zero and no response reserve is set. Use
    /// [`with_response_reserve`](Self::with_response_reserve) to carve out
    /// headroom for the reply.
    pub fn new(limit: usize) -> Self {
        Self {
            limit,
            system_tokens: 0,
            message_tokens: 0,
            tool_tokens: 0,
            response_reserve: 0,
        }
    }

    /// Set a reserve that must remain free for response generation.
    ///
    /// The reserve is subtracted from the effective budget when computing
    /// [`remaining`](Self::remaining) and when checking whether a response fits.
    /// This is a builder-style method intended to be chained after
    /// [`new`](Self::new).
    pub fn with_response_reserve(mut self, tokens: usize) -> Self {
        self.response_reserve = tokens;
        self
    }

    /// Add `tokens` to the system-prompt bucket.
    pub fn add_system(&mut self, tokens: usize) {
        self.system_tokens += tokens;
    }

    /// Add `tokens` to the conversation-messages bucket.
    pub fn add_messages(&mut self, tokens: usize) {
        self.message_tokens += tokens;
    }

    /// Add `tokens` to the tool-definitions bucket.
    pub fn add_tools(&mut self, tokens: usize) {
        self.tool_tokens += tokens;
    }

    /// Total tokens used (system + messages + tools).
    ///
    /// The response reserve is *not* included; use [`remaining`](Self::remaining)
    /// for the headroom that accounts for the reserve.
    pub fn used(&self) -> usize {
        self.system_tokens + self.message_tokens + self.tool_tokens
    }

    /// Remaining tokens (limit minus used minus reserve).
    ///
    /// Saturates at zero rather than underflowing when the budget is already
    /// over the limit.
    pub fn remaining(&self) -> usize {
        self.limit
            .saturating_sub(self.used() + self.response_reserve)
    }

    /// `true` if `response_tokens` fit within the remaining budget.
    ///
    /// Equivalent to `used + reserve + response_tokens <= limit`. A response
    /// that lands exactly on the limit is considered to fit.
    pub fn fits_response(&self, response_tokens: usize) -> bool {
        self.used() + self.response_reserve + response_tokens <= self.limit
    }

    /// `true` if the committed tokens plus the reserve already exceed the limit.
    ///
    /// When this returns `true`, no response of any size fits and you must trim
    /// the prompt before sending.
    pub fn is_over_budget(&self) -> bool {
        self.used() + self.response_reserve > self.limit
    }

    /// Assert that `response_tokens` fit; return [`BudgetExceeded`] if not.
    ///
    /// # Errors
    ///
    /// Returns [`BudgetExceeded`] when the response would push total usage past
    /// the limit. The error carries [`over_by`](BudgetExceeded::over_by) so you
    /// know how many tokens to free.
    pub fn check_response(&self, response_tokens: usize) -> Result<(), BudgetExceeded> {
        if self.fits_response(response_tokens) {
            Ok(())
        } else {
            Err(BudgetExceeded {
                used: self.used() + self.response_reserve,
                requested: response_tokens,
                limit: self.limit,
            })
        }
    }

    /// Fraction of the limit currently used, in the range `[0.0, 1.0]`.
    ///
    /// A zero limit reports `1.0` (fully consumed). Values can exceed `1.0` if
    /// usage has overrun the limit.
    pub fn fraction_used(&self) -> f64 {
        if self.limit == 0 {
            1.0
        } else {
            self.used() as f64 / self.limit as f64
        }
    }

    /// The configured context-window limit.
    pub fn limit(&self) -> usize {
        self.limit
    }

    /// Tokens currently committed to the system-prompt bucket.
    pub fn system_tokens(&self) -> usize {
        self.system_tokens
    }

    /// Tokens currently committed to the conversation-messages bucket.
    pub fn message_tokens(&self) -> usize {
        self.message_tokens
    }

    /// Tokens currently committed to the tool-definitions bucket.
    pub fn tool_tokens(&self) -> usize {
        self.tool_tokens
    }

    /// The configured response reserve.
    pub fn response_reserve(&self) -> usize {
        self.response_reserve
    }

    /// Reset all token counts to zero.
    ///
    /// The [`limit`](Self::limit) and [`response_reserve`](Self::response_reserve)
    /// are preserved, so the same budget can be reused for a fresh conversation.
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
    fn fits_response_respects_reserve() {
        let mut b = ContextBudget::new(1000).with_response_reserve(300);
        b.add_messages(500);
        // 500 + 300 reserve + 200 = 1000 -> fits exactly.
        assert!(b.fits_response(200));
        // One more token overflows.
        assert!(!b.fits_response(201));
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
    fn check_response_err_fields_include_reserve() {
        let mut b = ContextBudget::new(1000).with_response_reserve(100);
        b.add_messages(900);
        let err = b.check_response(200).unwrap_err();
        // `used` reported by the error includes the reserve.
        assert_eq!(err.used, 1000);
        assert_eq!(err.requested, 200);
        assert_eq!(err.limit, 1000);
    }

    #[test]
    fn over_by_reports_deficit() {
        let mut b = ContextBudget::new(1000);
        b.add_messages(900);
        let err = b.check_response(300).unwrap_err();
        // 900 + 300 - 1000 = 200.
        assert_eq!(err.over_by(), 200);
    }

    #[test]
    fn is_over_budget_detects_overrun() {
        let mut b = ContextBudget::new(1000).with_response_reserve(100);
        assert!(!b.is_over_budget());
        b.add_messages(950);
        // 950 + 100 reserve = 1050 > 1000.
        assert!(b.is_over_budget());
    }

    #[test]
    fn error_display() {
        let e = BudgetExceeded {
            used: 900,
            requested: 200,
            limit: 1000,
        };
        let s = e.to_string();
        assert!(s.contains("900"));
        assert!(s.contains("1000"));
        assert!(s.contains("over by 100"));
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
    fn reset_clears_counts_but_keeps_config() {
        let mut b = ContextBudget::new(1000).with_response_reserve(128);
        b.add_system(100);
        b.add_messages(200);
        b.reset();
        assert_eq!(b.used(), 0);
        assert_eq!(b.limit(), 1000);
        assert_eq!(b.response_reserve(), 128);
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
