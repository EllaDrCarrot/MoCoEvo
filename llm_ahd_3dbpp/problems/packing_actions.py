"""Evidence-aware, auditable choice among available MCTS expansion actions."""

import math


EFFECT_KEY = {"generator": "effect_generator_given_base_scorer",
              "scorer": "effect_scorer_given_base_generator"}


def choose_contextual_action(tree, parent, role, available, feedback, replay, events, swap,
                             replay_donor_available):
    """Prefer a matching observed opportunity, then use smoothed UCB as a tie-break.

    Rules use measured trajectory and replay signals as *opportunities*, never
    as proof that an edit will improve the whole solver. Scores and raw signals
    are returned so every choice can be audited after evaluation.
    """
    steps = [step for case in feedback.get("cases", []) for step in case.get("steps", [])]
    gaps = [step for step in steps if step.get("coverage_probe", {}).get("missed_legal_count", 0) > 0]
    capped_gaps = sum(bool(step.get("at_candidate_cap")) for step in gaps)
    uncapped_gaps = len(gaps) - capped_gaps
    replay_measured = bool(replay and replay.get("status") == "measured")
    replay_comparisons = [
        comp for row in (replay.get("cases", []) if replay_measured else [])
        for comp in row.get("comparisons", [])
    ]
    scorer_ranking_reversals = sum(
        1 for comp in replay_comparisons if comp.get("observations", {}).get("scorer_ranking_reversal")
    )
    generator_coverage_omissions = sum(
        1 for comp in replay_comparisons if comp.get("observations", {}).get("generator_coverage_omission")
    )
    scorer_ambiguous_steps = 0
    for step in steps:
        if step.get("terminal", False):
            continue
        if step.get("coverage_probe", {}).get("missed_legal_count", 0) != 0:
            continue
        legal_count = step.get("candidate_counts", {}).get("legal")
        example_count = len(step.get("candidate_examples", []))
        if (legal_count if isinstance(legal_count, int) else 0) < 2 and example_count < 2:
            continue
        credit = step.get("gae")
        if credit is None:
            credit = step.get("td_error")
        if isinstance(credit, (int, float)) and credit < 0:
            scorer_ambiguous_steps += 1
    means = replay.get("mean_effects", {}) if replay_measured else {}
    replay_effect = means.get(EFFECT_KEY.get(role))
    interaction = means.get("interaction")
    min_effect = tree.options.get("replay_guidance", {}).get("min_effect", .01)
    positive_replay = replay_effect is not None and replay_effect >= min_effect
    swap_reward = (swap or {}).get("donor_observed_pair_reward")
    parent_reward = getattr(parent, "reward", None)
    swap_competitive = (
        swap_reward is None
        or parent_reward is None
        or float(swap_reward) >= float(parent_reward) - 0.005
    )
    direct_swap = bool(positive_replay and swap and swap.get("preferred_replay_donor") and swap_competitive)
    recent = [event.get("objective_delta_vs_parent") for event in events if event.get("role") == role]
    recent = [gain for gain in recent if gain is not None][-2:]
    stalled = len(recent) == 2 and all(gain <= 1e-12 for gain in recent)
    path_gains = []
    node = parent
    while node.parent is not None and node.parent.reward is not None:
        path_gains.append(node.reward - node.parent.reward)
        node = node.parent
    mixed_path = any(gain > 1e-12 for gain in path_gains) and any(gain < -1e-12 for gain in path_gains)
    signals = {"verified_gap_steps": len(gaps), "capped_gap_steps": capped_gaps,
               "uncapped_gap_steps": uncapped_gaps,
               "scorer_ranking_reversals": scorer_ranking_reversals,
               "generator_coverage_omissions": generator_coverage_omissions,
               "scorer_ambiguous_steps": scorer_ambiguous_steps,
               "replay_effect": replay_effect,
               "replay_interaction": interaction, "replay_donor": replay.get("donor") if replay else None,
               "direct_replay_swap": direct_swap,
               "replay_donor_available_for_e": replay_donor_available,
               "recent_role_gains": recent,
               "recent_role_stalled": stalled, "mixed_gain_path": mixed_path}

    role_total = sum(stat["visits"] for key, stat in tree.action_stats.items()
                     if key.startswith(role + ":"))
    candidates = []
    for order, action in enumerate(tree.EXPANSION_ACTIONS):
        if action not in available:
            continue
        priority, rule = 0, "no_specific_evidence"
        if action == "r1" and direct_swap:
            priority, rule = 3, "positive_same_prefix_replay_and_unseen_donor_swap"
        elif action == "m1" and role == "generator" and (gaps or generator_coverage_omissions > 0):
            priority = 2 if (uncapped_gaps >= capped_gaps or generator_coverage_omissions > 0) else 1
            rule = "verified_legal_candidates_missing_from_G"
        elif action == "m1" and role == "scorer" and scorer_ranking_reversals > 0:
            priority, rule = 2, "verified_scorer_ranking_reversal_redesign_S"
        elif action == "m2" and role == "generator" and capped_gaps:
            priority = 2 if capped_gaps > uncapped_gaps else 1
            rule = "verified_gap_at_candidate_cap_tune_G_order_or_budget"
        elif action == "m2" and role == "scorer" and scorer_ambiguous_steps > 0:
            priority, rule = 1, "legal_candidates_present_with_negative_credit_tune_S"
        elif action == "e" and positive_replay and replay_donor_available:
            priority, rule = 2, "positive_donor_module_replay_borrow_mechanism"
        elif action == "e" and stalled:
            priority, rule = 2, "two_recent_same_role_edits_without_gain_diversify"
        elif action == "e" and interaction is not None and abs(interaction) >= min_effect:
            priority, rule = 1, "measured_replay_interaction_borrow_donor_idea"
        elif action == "s1" and mixed_path:
            priority, rule = 1, "mixed_gains_along_parent_path_synthesize"
        elif action == "s1" and stalled and len(path_gains) >= 2:
            priority, rule = 1, "stalled_role_with_multi_step_path_synthesize"
        elif action == "r1":
            rule = "unseen_pool_pair_without_direct_replay_witness"

        stat = tree.action_stats.get(f"{role}:{action}", {})
        visits = stat.get("visits", 0)
        observed_gain = stat.get("gain_sum", 0.0) / visits if visits else 0.0
        if priority >= 1 and visits and observed_gain <= 0:
            priority = 0 if action == "r1" else max(0, priority - 1)
            rule += "_reduced_after_nonpositive_role_history"
        exploration = tree.options.get("action_exploration", .1) * math.sqrt(
            math.log(role_total + 2) / (visits + 1))
        candidates.append({"action": action, "evidence_priority": priority, "rule": rule,
                           "role_visits": visits, "observed_mean_reward_gain": observed_gain,
                           "exploration_bonus": exploration,
                           "tie_break_score": observed_gain + exploration, "order": order})
    if not candidates:
        raise ValueError("No available MCTS expansion action")
    chosen = max(candidates, key=lambda row: (row["evidence_priority"], row["tie_break_score"],
                                               -row["order"]))
    decision = {"policy": "contextual_v1", "signals": signals, "candidates": candidates,
                "chosen_rule": chosen["rule"], "chosen_priority": chosen["evidence_priority"],
                "chosen_tie_break_score": chosen["tie_break_score"],
                "reason": (f"{chosen['rule']}; evidence_priority={chosen['evidence_priority']}; "
                           f"role_history={chosen['role_visits']}; "
                           f"gain_plus_exploration={chosen['tie_break_score']:.6f}")}
    return chosen["action"], decision
