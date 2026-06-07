//! Integration tests exercising `llm-context-budget` as an external consumer.

use llm_context_budget::{BudgetExceeded, ContextBudget};

/// Walk a small agent loop: assemble a prompt, check the response fits, then
/// grow the history until it no longer does.
#[test]
fn agent_loop_until_over_budget() {
    let mut budget = ContextBudget::new(4096).with_response_reserve(512);
    budget.add_system(300);
    budget.add_tools(400);

    // First turn: plenty of room.
    budget.add_messages(500);
    assert!(budget.check_response(800).is_ok());
    assert_eq!(budget.used(), 300 + 400 + 500);

    // Pile on history until a 800-token reply no longer fits.
    let mut turns = 0;
    while budget.check_response(800).is_ok() {
        budget.add_messages(400);
        turns += 1;
        assert!(turns < 100, "loop should terminate well before 100 turns");
    }

    assert!(budget.is_over_budget() || !budget.fits_response(800));
}

#[test]
fn reset_reuses_configuration() {
    let mut budget = ContextBudget::new(2000).with_response_reserve(256);
    budget.add_system(100);
    budget.add_messages(900);
    assert_eq!(budget.used(), 1000);

    budget.reset();
    assert_eq!(budget.used(), 0);
    assert_eq!(budget.limit(), 2000);
    assert_eq!(budget.response_reserve(), 256);
    // After reset the full window (minus reserve) is available again.
    assert_eq!(budget.remaining(), 2000 - 256);
}

#[test]
fn error_round_trips_through_std_error() {
    let mut budget = ContextBudget::new(1000);
    budget.add_messages(950);

    let err: BudgetExceeded = budget.check_response(200).unwrap_err();
    assert_eq!(err.over_by(), 950 + 200 - 1000);

    // It implements std::error::Error, so it can be boxed like any error.
    let boxed: Box<dyn std::error::Error> = Box::new(err);
    assert!(boxed.to_string().contains("context budget exceeded"));
}

#[test]
fn fraction_used_tracks_consumption() {
    let mut budget = ContextBudget::new(1000);
    assert_eq!(budget.fraction_used(), 0.0);
    budget.add_messages(500);
    assert!((budget.fraction_used() - 0.5).abs() < 1e-9);
    budget.add_messages(500);
    assert!((budget.fraction_used() - 1.0).abs() < 1e-9);
}

#[test]
fn cloning_enables_speculative_checks() {
    let mut budget = ContextBudget::new(1000);
    budget.add_messages(600);

    // Speculatively check "what if I add 300 more tokens of history?"
    let mut speculative = budget.clone();
    speculative.add_messages(300);
    assert!(!speculative.fits_response(200));

    // The original budget is untouched.
    assert!(budget.fits_response(200));
    assert_eq!(budget.message_tokens(), 600);
}
