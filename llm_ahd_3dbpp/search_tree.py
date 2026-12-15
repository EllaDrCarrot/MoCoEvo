"""Lineage graph and symmetric Discounted-UCB module/operator controller.

Maintains parent-child program lineage (for `s1` ancestor synthesis and `r1`
module-pool crossover), K-module Discounted-UCB role selection with
counterexample/replay attribution, and per-operator gain statistics.
Parent selection itself is governed by `ParetoArchive.select_parent_tchebycheff`.
"""
import math


class LineageNode:
    def __init__(self, name, reward, parent=None):
        self.name = name
        self.parent = parent
        self.depth = parent.depth + 1 if parent else 0
        self.children = []
        self.visits = 1
        self.reward = reward
        self.attempts = 0
        self.failed_attempts = 0
        self.consecutive_failures = 0
        self.modules = {}
        self.actions = {}
        self.incoming_role = None
        self.behavior_duplicate_of = None

    def add_child(self, child_node):
        self.children.append(child_node)


# Backward-compatible alias
MCTSNode = LineageNode


class ProgramSearch:
    # e merges the previous e1/e2; r1 is a direct, model-free module swap.
    EXPANSION_ACTIONS = ("m1", "m2", "e", "s1", "r1")

    def __init__(self, root_name, reward, options):
        self.options = options
        self.root = LineageNode(root_name, reward)
        self.nodes = {root_name: self.root}
        self.action_stats = {}
        self.dependency_stats = {}
        self.role_stats = {}
        self.recent_roles = []
        self.stale_counts = {}
        self.last_role_decision = None

    def _global_role_streak(self, role_name):
        streak = 0
        for r in reversed(self.recent_roles):
            if r == role_name:
                streak += 1
            else:
                break
        return streak

    def _branch_role_streak(self, node, role_name):
        streak = 0
        cur = node
        while cur is not None and cur.incoming_role == role_name:
            streak += 1
            cur = cur.parent
        return streak

    def mark_role_progress(self, role_name):
        """Credit a role symmetrically when it strictly advances the 2D Pareto front (e.g., via CVaR_10%)."""
        st = self.role_stats.setdefault(role_name, {
            "visits": 0, "gain_sum": 0.0, "improvements": 0,
            "d_visits": 0.0, "d_reward": 0.0, "last_step": -1,
        })
        st["d_reward"] = min(max(1.0, float(st.get("d_visits", 0.0))), float(st.get("d_reward", 0.0)) + 0.35)
        st["improvements"] = int(st.get("improvements", 0)) + 1

    def select_module(self, node, roles, feedback, preferred_role=None, replay_role=None,
                      *, counterexample_role=None):
        """Domain-agnostic K-module symmetric Discounted-UCB role bandit (Garivier & Moulines, 2011).

        When Stage 2 verified counterexample attribution (`counterexample_role`) identifies the
        faulty module (e.g., `offered_by_G=True` -> `scorer`), warmup and UCB bias prioritize that
        module while preserving periodic anti-starvation probes on peer modules.
        """
        warmup_visits = int(self.options.get("role_warmup_visits", 2))
        max_starve_gap = int(self.options.get("max_role_starve_gap", max(6, 4 * len(roles))))
        c_ucb = float(self.options.get("role_ucb_c", 0.28))
        step_now = len(self.recent_roles)

        def _rstat(r):
            return self.role_stats.get(r, {
                "visits": 0, "gain_sum": 0.0, "improvements": 0,
                "d_visits": 0.0, "d_reward": 0.0, "last_step": -1,
            })

        visits_map = {r: int(_rstat(r).get("visits", 0)) for r in roles}
        starve_gaps = {r: step_now - int(_rstat(r).get("last_step", -1)) for r in roles}
        gs = {r: self._global_role_streak(r) for r in roles}

        # 1. Symmetric warm-up (or targeted counterexample warm-up in Stage 2)
        if counterexample_role in roles:
            under_warmed = [counterexample_role] if visits_map[counterexample_role] < warmup_visits else []
        else:
            under_warmed = [r for r in roles if visits_map[r] < warmup_visits]
        if under_warmed:
            chosen = min(under_warmed, key=lambda r: (visits_map[r], roles.index(r)))
            gate_tier = "tier0_counterexample_warmup" if counterexample_role in roles else "tier0_symmetric_warmup"
            decision_reason = f"{gate_tier}(visits={visits_map[chosen]}/{warmup_visits})"
            scores_dbg = {}
        else:
            # 2. Anti-starvation floor: periodically re-probe any long-unvisited module
            eff_starve_gap = max_starve_gap + 2 if counterexample_role in roles else max_starve_gap
            starved = [r for r in roles if starve_gaps[r] >= eff_starve_gap]
            if starved:
                chosen = max(starved, key=lambda r: (starve_gaps[r], -roles.index(r)))
                gate_tier = "tier1_anti_starvation_probe"
                decision_reason = f"anti_starvation(gap={starve_gaps[chosen]}>={eff_starve_gap})"
                scores_dbg = {}
            else:
                # 3. Non-stationary Discounted-UCB across all K modules
                total_d = sum(float(_rstat(r).get("d_visits", 0.0)) for r in roles)
                scores_dbg = {}
                for r in roles:
                    st = _rstat(r)
                    dv = float(st.get("d_visits", 0.0))
                    dr = float(st.get("d_reward", 0.0))
                    mean_prod = dr / max(1e-6, dv) if dv > 1e-6 else 0.25
                    explore = c_ucb * math.sqrt(math.log(total_d + 2.0) / (dv + 0.5))
                    bonus = 0.0
                    if r == counterexample_role:
                        bonus += float(self.options.get("counterexample_module_bonus", 0.18))
                    if r == replay_role:
                        bonus += float(self.options.get("replay_module_bonus", 0.06))
                    elif r == preferred_role:
                        bonus += 0.03
                    scores_dbg[r] = round(mean_prod + explore + bonus, 5)
                chosen = max(roles, key=lambda r: (scores_dbg[r], -roles.index(r)))
                gate_tier = "tier2_discounted_ucb"
                decision_reason = f"discounted_ucb(scores={scores_dbg})"

        self.last_role_decision = {
            "chosen_role": chosen,
            "eligible_roles": list(roles),
            "gate_tier": gate_tier,
            "reason": decision_reason,
            "global_streaks": gs,
            "starve_gaps": starve_gaps,
            "d_ucb_scores": scores_dbg,
            "visits": visits_map,
            "d_prod": {
                r: round(
                    float(_rstat(r).get("d_reward", 0.0)) / max(1e-6, float(_rstat(r).get("d_visits", 0.0))),
                    4,
                )
                for r in roles
            },
            "preferred_role": preferred_role,
            "replay_role": replay_role,
            "counterexample_role": counterexample_role,
        }
        return chosen

    def select_action(self, role, available):
        """UCB over module/action pairs, using whole G/S objective gain as feedback."""
        candidates = [a for a in self.EXPANSION_ACTIONS if a in available]
        if self.options.get("action_coverage", False):
            globally_unseen = [a for a in candidates if not any(
                key.endswith(":" + a) and stat["visits"] > 0
                for key, stat in self.action_stats.items())]
            if globally_unseen:
                return globally_unseen[0]
        unseen = [a for a in candidates if self.action_stats.get(f"{role}:{a}", {}).get("visits", 0) == 0]
        if unseen:
            return unseen[0]
        total = sum(s["visits"] for s in self.action_stats.values())

        def ucb(action):
            stat = self.action_stats[f"{role}:{action}"]
            return stat["gain_sum"] / stat["visits"] + self.options.get("action_exploration", .1) * math.sqrt(
                math.log(total + 1) / stat["visits"])
        return max(candidates, key=ucb)

    def record(self, parent, role, reward, child_name=None, action=None, outcome=None, *, allow_positive_gain=True):
        if outcome is None:
            outcome = "tree_node" if child_name is not None else "failure"
        parent_reward = 0.0 if parent.reward is None else float(parent.reward)
        failure_penalty = self.options.get("failure_gain_penalty", 0.05)
        is_error = False
        if outcome in ("duplicate", "ast_duplicate", "probe_duplicate"):
            parent.failed_attempts += 1
            parent.consecutive_failures += 1
            gain = 0.0
        elif child_name is not None or outcome in ("tree_node", "behavior_duplicate"):
            parent.attempts += 1
            parent.consecutive_failures = 0
            gain = float(reward) - parent_reward
        else:
            is_error = True
            parent.failed_attempts += 1
            parent.consecutive_failures += 1
            gain = max(float(reward) - parent_reward, -failure_penalty)

        if not allow_positive_gain:
            gain = min(gain, 0.0)
        stat = parent.modules.setdefault(role, {"visits": 0, "gain_sum": 0.0})
        stat["visits"] += 1
        stat["gain_sum"] += gain
        if is_error:
            stat["failures"] = stat.get("failures", 0) + 1

        # Symmetric K-module Discounted-UCB productivity update
        gamma = float(self.options.get("role_bandit_gamma", 0.88))
        for st_any in self.role_stats.values():
            st_any["d_visits"] = float(st_any.get("d_visits", 0.0)) * gamma
            st_any["d_reward"] = float(st_any.get("d_reward", 0.0)) * gamma
        step_idx = len(self.recent_roles)
        self.recent_roles.append(role)
        if len(self.recent_roles) > 250:
            self.recent_roles = self.recent_roles[-250:]
        r_stat = self.role_stats.setdefault(role, {
            "visits": 0, "gain_sum": 0.0, "improvements": 0,
            "d_visits": 0.0, "d_reward": 0.0, "last_step": -1,
        })
        r_stat["visits"] += 1
        r_stat["gain_sum"] += gain
        r_stat["last_step"] = step_idx
        if outcome in ("duplicate", "ast_duplicate", "probe_duplicate",
                       "behavior_duplicate", "execution_error", "fast_pruned"):
            prod = 0.0
        elif outcome == "tree_node" and gain > 5e-4:
            prod = min(1.0, 0.05 + 25.0 * gain)
            r_stat["improvements"] = int(r_stat.get("improvements", 0)) + 1
        else:
            prod = 0.0
        r_stat["d_visits"] = float(r_stat.get("d_visits", 0.0)) + 1.0
        r_stat["d_reward"] = float(r_stat.get("d_reward", 0.0)) + prod

        if parent.incoming_role and role in self.options.get("module_dependencies", {}).get(parent.incoming_role, []):
            edge = f"{parent.incoming_role}->{role}"
            coupled = self.dependency_stats.setdefault(edge, {"visits": 0, "gain_sum": 0.0})
            coupled["visits"] += 1
            coupled["gain_sum"] += gain
            if is_error:
                coupled["failures"] = coupled.get("failures", 0) + 1
        if action:
            key = f"{role}:{action}"
            for destination in (self.action_stats, parent.actions):
                action_stat = destination.setdefault(key, {"visits": 0, "gain_sum": 0.0})
                action_stat["visits"] += 1
                action_stat["gain_sum"] += gain
                if is_error:
                    action_stat["failures"] = action_stat.get("failures", 0) + 1

        if child_name is not None:
            child = LineageNode(child_name, reward, parent)
            child.incoming_role = role
            parent.add_child(child)
            self.nodes[child_name] = child
        parent.visits += 1
        improved = outcome == "tree_node" and child_name is not None and gain > 1e-12
        self.stale_counts[parent.name] = 0 if improved else self.stale_counts.get(parent.name, 0) + 1

    def snapshot(self):
        return {
            "action_stats": self.action_stats,
            "dependency_stats": self.dependency_stats,
            "role_stats": self.role_stats,
            "recent_roles": list(self.recent_roles),
            "stale_counts": dict(self.stale_counts),
            "virtual_root": ({"visits": self.root.visits}
                             if getattr(self, "virtual_root", False) else None),
            "nodes": [
                {
                    "name": n.name,
                    "parent": n.parent.name if n.parent and n.parent.reward is not None else None,
                    "reward": n.reward,
                    "visits": n.visits,
                    "attempts": n.attempts,
                    "failed_attempts": n.failed_attempts,
                    "consecutive_failures": n.consecutive_failures,
                    "modules": n.modules,
                    "actions": n.actions,
                    "depth": n.depth,
                    "incoming_role": n.incoming_role,
                    "behavior_duplicate_of": n.behavior_duplicate_of,
                }
                for n in self.nodes.values()
            ],
        }

    @classmethod
    def restore(cls, data, options):
        root = data["nodes"][0]
        tree = cls(root["name"], root["reward"], options)
        virtual = data.get("virtual_root")
        if virtual:
            first = tree.root
            tree.root = LineageNode("__virtual_root__", None)
            tree.root.visits = virtual.get("visits", 1)
            tree.root.add_child(first)
            first.parent = tree.root
            first.depth = 0
            tree.virtual_root = True
        for row in data["nodes"]:
            if row["parent"] is None:
                if virtual:
                    node = tree.nodes.get(row["name"])
                    if node is None:
                        node = LineageNode(row["name"], row["reward"], tree.root)
                        node.depth = 0
                        tree.root.add_child(node)
                        tree.nodes[node.name] = node
                else:
                    node = tree.root
            else:
                parent = tree.nodes[row["parent"]]
                node = LineageNode(row["name"], row["reward"], parent)
                parent.add_child(node)
                tree.nodes[node.name] = node
            node.visits = row.get("visits", 1)
            node.depth = row.get("depth", node.depth)
            node.attempts = row.get("attempts", 0)
            node.failed_attempts = row.get("failed_attempts", 0)
            node.consecutive_failures = row.get("consecutive_failures", 0)
            node.modules = row.get("modules", {})
            node.actions = row.get("actions", {})
            node.incoming_role = row.get(
                "incoming_role",
                next((r for r in options.get("module_roles", ()) if row["name"].endswith("_" + r)), None),
            )
            node.behavior_duplicate_of = row.get("behavior_duplicate_of")
        tree.action_stats = data.get("action_stats", {})
        tree.dependency_stats = data.get("dependency_stats", {})
        tree.role_stats = data.get("role_stats", {})
        tree.recent_roles = list(data.get("recent_roles", []))
        legacy_stale = (data.get("strategy_state") or {}).get("stale") or {}
        tree.stale_counts = dict(data.get("stale_counts", legacy_stale))
        return tree


def compare_cases(parent, child, tolerance):
    """Select by mean objective; tolerance only labels per-case regressions for feedback."""
    deltas, regressions = [], []
    recovery = False
    for old, new in zip(parent, child):
        a, b = old["metrics"], new["metrics"]
        if not b["valid_execution"]:
            return {"accepted": False, "reason": "child_execution_error", "case_id": new["case_id"]}
        if not a["valid_execution"]:
            recovery = True
            continue
        delta = b["objective"] - a["objective"]
        deltas.append(delta)
        if delta < -tolerance - 1e-12 or (a["completed"] and not b["completed"]):
            regressions.append(new["case_id"])
    improved = recovery or (bool(deltas) and sum(deltas) / len(deltas) > 1e-12)
    accepted = improved
    return {"accepted": accepted, "reason": "recovered_execution" if recovery else
            "improved_mean" if accepted else "no_improvement", "regressions": regressions,
            "objective_deltas": deltas, "recovered_execution": recovery}

