"""Index evaluated module versions and propose unseen complete combinations with role-isolated marginal credit."""
from collections import defaultdict
from .domain import program_id


def _valid_case_objectives(cases):
    return {
        c["metrics"]["instance_id"]: c["metrics"]["objective"]
        for c in cases
        if c.get("metrics", {}).get("valid_execution")
        and c.get("metrics", {}).get("objective") is not None
        and "instance_id" in c.get("metrics", {})
    }


class ModulePool:
    """Track single-module provenance and paired marginal credit across complete combinations.

    Important: direct parent->child deltas are attributed ONLY to `node.incoming_role`
    (the module actually edited on that edge), and cross-peer credit is computed via
    shared-partner marginal contrasts so an unmodified module is never penalized for
    a broken partner edit.
    """
    def __init__(self, results, tree, excluded_pairs=None):
        self.results = results
        self.roles = tuple(next(iter(results.values())).programs)
        self.versions = {role: {} for role in self.roles}
        self.seen_pairs = set(excluded_pairs or ())
        accumulators = {role: {} for role in self.roles}
        # by_role_and_peer[role][peer_sig][source_id] -> best valid reward observed on that exact (source_id, peer_sig)
        by_role_and_peer = {role: defaultdict(dict) for role in self.roles}

        for name, result in results.items():
            ids = {role: program_id(path.read_text(encoding="utf-8"))
                   for role, path in result.programs.items()}
            self.seen_pairs.add(tuple(ids[role] for role in self.roles))
            node = tree.nodes[name]
            node_reward = node.reward
            edited_role = getattr(node, "incoming_role", None)
            marginal_gain = (
                float(node_reward) - float(node.parent.reward)
                if node_reward is not None and node.parent is not None and node.parent.reward is not None
                else None
            )
            case_objs = _valid_case_objectives(result.cases)
            valid_exec = bool(case_objs) and len(case_objs) == len(result.cases)

            for role, source_id in ids.items():
                entry = self.versions[role].setdefault(source_id, {
                    "source_id": source_id,
                    "origin_node": name,
                    "seen_in": [],
                    "best_observed_pair_reward": node_reward,
                    "distinct_peers": 0,
                    "mean_observed_pair_reward": 0.0,
                    "direct_edit_credit": 0.0,
                    "cross_peer_credit": 0.0,
                    "case_best_objectives": {},
                })
                acc = accumulators[role].setdefault(source_id, {
                    "peers": set(),
                    "reward_sum": 0.0,
                    "reward_count": 0,
                    "direct_sum": 0.0,
                    "direct_count": 0,
                })
                entry["seen_in"].append(name)
                peer_sig = tuple((r, ids[r]) for r in self.roles if r != role)
                acc["peers"].add(peer_sig)

                if node_reward is not None and valid_exec:
                    if entry["best_observed_pair_reward"] is None or node_reward > entry["best_observed_pair_reward"]:
                        entry["best_observed_pair_reward"] = node_reward
                    acc["reward_sum"] += float(node_reward)
                    acc["reward_count"] += 1
                    prev_r = by_role_and_peer[role][peer_sig].get(source_id)
                    if prev_r is None or float(node_reward) > prev_r:
                        by_role_and_peer[role][peer_sig][source_id] = float(node_reward)

                # Isolate direct step credit strictly to the role modified on this tree edge!
                if marginal_gain is not None and edited_role == role:
                    acc["direct_sum"] += marginal_gain
                    acc["direct_count"] += 1

                best_cases = entry["case_best_objectives"]
                for iid, obj in case_objs.items():
                    if iid not in best_cases or obj > best_cases[iid]:
                        best_cases[iid] = obj

        # Compute exact leave-one-out marginal contrasts across identical fixed partners
        paired_contrasts = {role: defaultdict(list) for role in self.roles}
        for role, peer_groups in by_role_and_peer.items():
            for peer_sig, cand_scores in peer_groups.items():
                if len(cand_scores) < 2:
                    continue
                total_r = sum(cand_scores.values())
                k = len(cand_scores)
                for sid, r_val in cand_scores.items():
                    others_mean = (total_r - r_val) / (k - 1)
                    paired_contrasts[role][sid].append(r_val - others_mean)

        for role, entries in self.versions.items():
            for source_id, entry in entries.items():
                acc = accumulators[role][source_id]
                entry["distinct_peers"] = len(acc["peers"])
                entry["mean_observed_pair_reward"] = (
                    acc["reward_sum"] / acc["reward_count"] if acc["reward_count"] > 0 else 0.0
                )
                direct_credit = (
                    acc["direct_sum"] / acc["direct_count"] if acc["direct_count"] > 0 else 0.0
                )
                entry["direct_edit_credit"] = direct_credit
                contrasts = paired_contrasts[role].get(source_id, [])
                entry["paired_contrast_count"] = len(contrasts)
                entry["cross_peer_credit"] = (
                    sum(contrasts) / len(contrasts) if contrasts else direct_credit
                )

    def describe(self, programs, new_node=None):
        """Record exact source identity and first archive node for each module."""
        return {
            role: {
                "source_id": (source_id := program_id(path.read_text(encoding="utf-8"))),
                "origin_node": self.versions[role].get(source_id, {}).get("origin_node", new_node),
            }
            for role, path in programs.items()
        }

    def swap_candidate(self, parent_name, role, preferred_donor=None):
        """Choose an unseen one-role swap using role-isolated paired marginal credit."""
        parent = self.results[parent_name]
        parent_ids = {r: program_id(path.read_text(encoding="utf-8"))
                      for r, path in parent.programs.items()}
        parent_case_objs = _valid_case_objectives(parent.cases)
        parent_mean = (sum(parent_case_objs.values()) / len(parent_case_objs)) if parent_case_objs else None
        choices = []
        for source_id, entry in self.versions[role].items():
            if source_id == parent_ids[role]:
                continue
            proposed = {**parent_ids, role: source_id}
            if tuple(proposed[r] for r in self.roles) in self.seen_pairs:
                continue
            if parent_mean is not None and entry["best_observed_pair_reward"] is not None:
                if entry["best_observed_pair_reward"] < parent_mean - 0.03:
                    continue
                if entry.get("paired_contrast_count", 0) >= 2 and entry["cross_peer_credit"] < -0.02:
                    continue
            cand_objs = entry.get("case_best_objectives", {})
            common_ids = [iid for iid in parent_case_objs if iid in cand_objs]
            comp_gain = (
                sum(max(0.0, cand_objs[iid] - parent_case_objs[iid]) for iid in common_ids) / len(common_ids)
                if common_ids else 0.0
            )
            choices.append((entry, comp_gain))
        if not choices:
            return None
        preferred_id = None
        if preferred_donor in self.results:
            preferred_id = program_id(self.results[preferred_donor].programs[role].read_text(encoding="utf-8"))
        ranked = sorted(
            choices,
            key=lambda pair: (
                pair[0]["source_id"] == preferred_id,
                pair[1] > 0.005,
                round(pair[1], 6),
                round(pair[0]["cross_peer_credit"], 6),
                pair[0]["best_observed_pair_reward"] or float("-inf"),
                pair[0]["distinct_peers"],
                pair[0]["origin_node"],
            ),
            reverse=True,
        )
        chosen, chosen_comp = ranked[0]
        return {
            **{k: v for k, v in chosen.items() if k != "case_best_objectives"},
            "donor": chosen["origin_node"],
            "donor_observed_pair_reward": chosen.get("best_observed_pair_reward"),
            "preferred_replay_donor": bool(preferred_id and chosen["source_id"] == preferred_id),
            "complementarity_gain": chosen_comp,
        }

    def snapshot(self):
        return {
            "roles": list(self.roles),
            "evaluated_combinations": len(self.seen_pairs),
            "versions": {
                role: [
                    {k: v for k, v in entry.items() if k != "case_best_objectives"}
                    for entry in entries.values()
                ]
                for role, entries in self.versions.items()
            },
        }
