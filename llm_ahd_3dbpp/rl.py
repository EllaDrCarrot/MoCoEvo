
import numpy as np


def generalized_advantages(rewards, values, next_values, gamma, trace_lambda):
    deltas = np.asarray(rewards) + gamma*np.asarray(next_values) - np.asarray(values)
    advantages = np.zeros(len(deltas))
    carry = 0.0

    for step in reversed(range(len(deltas))):
        carry = deltas[step] + gamma*trace_lambda*carry
        advantages[step] = carry
    return deltas, advantages

def train_value(episodes, options):

    x = np.concatenate([e["features"] for e in episodes])
    mc = np.concatenate([e["returns"] for e in episodes])
    # Each episode has equal total weight: long/easy episodes must not dominate.
    mass = np.concatenate([np.full(len(e["returns"]), 1/len(e["returns"])) for e in episodes])
    mass /= mass.sum()
    scale = np.sqrt(np.sum(mass[:, None]*x*x, axis=0))
    scale[scale < 1e-12] = 1.0
    z = x/scale
    regularizer = np.eye(x.shape[1])*options["ridge"]
    if np.all(x[:, 0] == 1):
        regularizer[0, 0] = 0.0  # Do not penalize the intercept.
    system = z.T @ (mass[:, None]*z) + regularizer
    def fit(target):
        return np.linalg.solve(system, z.T @ (mass*target))/scale
    weights = fit(mc)
    losses = []
    method = options.get("value_method", "mc")
    for _ in range(options.get("train_iterations", 30) if method == "td_lambda" else 0):
        targets = []
        for e in episodes:
            values = e["features"] @ weights
            next_values = e["next_features"] @ weights
            next_values[-1] = 0.0
            _, advantage = generalized_advantages(e["rewards"], values, next_values,
                                                  options["gamma"], options.get("trace_lambda", .95))

            targets.extend(np.clip(values+advantage, -options["height_penalty"], 1.0))
        target = np.asarray(targets)
        fitted = fit(target)
        weights = .5*weights + .5*fitted
        losses.append(float(np.mean((x @ weights-target)**2)))
    return weights, {"method": method, "samples": len(mc), "loss_history": losses,
                     "weighting": "equal_episode", "feature_scale": scale.tolist(),
                     "mc_mse": float(np.mean((x @ weights-mc)**2))}
