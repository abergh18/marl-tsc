"""Wrappers for minimum green times and peer rewarding."""

from __future__ import annotations

import math
import numpy as np
from gymnasium.spaces import MultiDiscrete
from pettingzoo.utils.wrappers import BaseParallelWrapper


class MinimumGreenTimeWrapper(BaseParallelWrapper):
    """Keeps a traffic light on a phase for a minimum number of steps."""

    def __init__(self, env, min_green_steps=10):
        super().__init__(env)
        self.min_green_steps = min_green_steps
        
        self.current_phase = {agent: 0 for agent in self.possible_agents}
        self.steps_since_switch = {agent: 0 for agent in self.possible_agents}

    def reset(self, seed=None, options=None):
        obs, infos = self.env.reset(seed=seed, options=options)
        
        for agent in self.possible_agents:
            self.current_phase[agent] = 0
            self.steps_since_switch[agent] = self.min_green_steps
            
        return obs, infos

    def step(self, actions):
        overridden_actions = {}

        for agent, requested_action in actions.items():
            if requested_action != self.current_phase[agent]:
                if self.steps_since_switch[agent] >= self.min_green_steps:
                    overridden_actions[agent] = requested_action
                    self.current_phase[agent] = requested_action
                    self.steps_since_switch[agent] = 1
                else:
                    overridden_actions[agent] = self.current_phase[agent]
                    self.steps_since_switch[agent] += 1
            else:
                overridden_actions[agent] = requested_action
                self.steps_since_switch[agent] += 1

        return self.env.step(overridden_actions)


# Peer rewarding


class ZeroSumCalculator:
    """Shares part of an agent's reward with its neighbouring agents."""

    def __init__(self, num_divisions: int):
        self.num_divisions = num_divisions
        self.portion_size = 1.0 / num_divisions

    def redistribute(
        self,
        rewards: dict[str, float],
        gifting_actions: dict[str, int],
        agent_ids: list[str],
        neighbours: dict[str, list[str]],
    ) -> dict[str, float]:
        """Redistribute rewards between neighbouring agents."""
        num_agents = len(agent_ids)

        if num_agents < 2:
            return rewards

        gifts = {
            agent: gifting_actions[agent] * self.portion_size * abs(rewards[agent])
            for agent in agent_ids
        }

        shares = {agent: 0.0 for agent in agent_ids}
        for agent in agent_ids:
            agent_neighbours = neighbours.get(agent, [])
            active_neighbours = [n for n in agent_neighbours if n in agent_ids]
            
            if active_neighbours:
                share_per_neighbour = gifts[agent] / len(active_neighbours)
                for neighbour in active_neighbours:
                    shares[neighbour] += share_per_neighbour
            else:
                shares[agent] += gifts[agent]

        redistributed = {}
        for agent in agent_ids:
            redistributed[agent] = rewards[agent] - gifts[agent] + shares[agent]

        return redistributed, shares

    def stats(
        self,
        rewards: dict[str, float],
        gifting_actions: dict[str, int],
        agent_ids: list[str],
    ) -> dict[str, float]:
        """Return simple gifting statistics for the training history."""
        fractions = [
            gifting_actions[agent] * self.portion_size
            for agent in agent_ids
        ]
        amounts = [
            gifting_actions[agent] * self.portion_size * abs(rewards[agent])
            for agent in agent_ids
        ]
        
        if not fractions:
            return {
                "mean_gift_fraction": 0.0,
                "gift_rate": 0.0,
                "mean_gift_amount": 0.0,
            }
            
        return {
            "mean_gift_fraction": float(sum(fractions) / len(fractions)),
            "gift_rate": float(sum(1 for f in fractions if f > 0) / len(fractions)),
            "mean_gift_amount": float(sum(amounts) / len(amounts)),
        }


class PeerRewardingWrapper(BaseParallelWrapper):
    """Adds a peer-rewarding action to each traffic-light agent."""

    def __init__(self, env, division: int | None = None, k_peers: int = 3):
        super().__init__(env)

        self.possible_agents = list(env.possible_agents)
        self.division = division if division is not None else 10
        self.calculator = ZeroSumCalculator(num_divisions=self.division)
        self.k =k_peers
        
        # Neighbours are found after the simulation starts.
        self.neighbours = None

        # Each action selects a traffic phase and a gift amount.
        self.action_spaces = {
            agent: MultiDiscrete([
                env.action_space(agent).n,
                self.division + 1,
            ])
            for agent in self.possible_agents
        }
        
    def _discover_neighbours_via_traci(self) -> dict[str, list[str]]:
        """Find each intersection's closest neighbours in the running simulation."""
        traci = self.env.unwrapped._traci
        valid_agents = self.possible_agents
        agent_coords = {}
        
        # Find the location of each traffic light.
        for agent in valid_agents:
            try:
                lanes = traci.trafficlight.getControlledLanes(agent)
                if not lanes:
                    continue
                    
                x_sum, y_sum = 0.0, 0.0
                for lane in lanes:
                    shape = traci.lane.getShape(lane)
                    # The final lane point is at the traffic light.
                    x, y = shape[-1]
                    x_sum += x
                    y_sum += y
                    
                avg_x = x_sum / len(lanes)
                avg_y = y_sum / len(lanes)
                agent_coords[agent] = (avg_x, avg_y)
            except Exception:
                pass
                
        # Link each traffic light to its closest neighbours.
        neighbours = {agent: set() for agent in valid_agents}
        k_neighbours = min(self.k, len(valid_agents) - 1)
        
        for agent in valid_agents:
            if agent not in agent_coords:
                continue
                
            x1, y1 = agent_coords[agent]
            distances = []
            
            for other_agent in valid_agents:
                if agent == other_agent or other_agent not in agent_coords:
                    continue
                
                x2, y2 = agent_coords[other_agent]
                dist = math.hypot(x2 - x1, y2 - y1)
                distances.append((dist, other_agent))
                
            distances.sort(key=lambda item: item[0])
            for dist, closest_agent in distances[:k_neighbours]:
                neighbours[agent].add(closest_agent)
                neighbours[closest_agent].add(agent)
                
        # Use all other agents if a location could not be found.
        for agent in valid_agents:
            if not neighbours[agent]:
                neighbours[agent] = [other for other in valid_agents if other != agent]
                
        return {agent: list(agent_neighbours) for agent, agent_neighbours in neighbours.items()}

    def action_space(self, agent):
        return self.action_spaces[agent]

    def reset(self, seed=None, options=None):
        obs, infos = self.env.reset(seed=seed, options=options)
        
        # The simulation must be running before neighbours can be found.
        if self.neighbours is None:
            self.neighbours = self._discover_neighbours_via_traci()
            print("\n=============================================")
            print("Discovered Network Neighbours (Live TraCI):")
            for a, n in self.neighbours.items():
                print(f"  {a} -> {n}")
            print("=============================================\n")

        infos = self._update_action_masks(infos)
        return obs, infos

    def step(self, actions):
        env_actions = {}
        gifting_actions = {}

        for agent, action in actions.items():
            # Split the combined action back into traffic and gifting choices.
            env_actions[agent] = action[0]
            gifting_actions[agent] = action[1]

        obs, rewards, terms, truncs, infos = self.env.step(env_actions)

        agent_ids = list(self.agents)

        if not agent_ids:
            return obs, {}, terms, truncs, infos

        # Keep a safe fallback if step is called before reset.
        if self.neighbours is None:
            self.neighbours = {a: [] for a in agent_ids}

        # The amount given is removed from the sender and shared with neighbours.
        redistributed, received= self.calculator.redistribute(
            rewards=rewards,
            gifting_actions=gifting_actions,
            agent_ids=agent_ids,
            neighbours=self.neighbours,
        )

        stats = self.calculator.stats(
            rewards=rewards,
            gifting_actions=gifting_actions,
            agent_ids=agent_ids,
        )

        for agent in agent_ids:
          agent_gift_amt = gifting_actions[agent] / self.division * abs(rewards[agent])
          infos[agent]["raw_traffic_reward"] = rewards[agent]
          infos[agent]["gift_fraction"]      = gifting_actions[agent] / self.division
          infos[agent]["gift_amount"]        = agent_gift_amt
          infos[agent]["received_amount"]    = received[agent]
          infos[agent]["net_transfer"]       = received[agent] - agent_gift_amt
          infos[agent]["mean_gift_fraction"] = stats["mean_gift_fraction"]
          infos[agent]["gift_rate"]          = stats["gift_rate"]
          infos[agent]["mean_gift_amount"]   = stats["mean_gift_amount"]
        
        infos = self._update_action_masks(infos)
        return obs, redistributed, terms, truncs, infos

    def _update_action_masks(self, infos):
        for agent, info in infos.items():
            if "action_mask" in info:
                traffic_mask = info["action_mask"]
                gifting_mask = np.ones(self.division + 1, dtype=np.float32)
                info["action_mask"] = np.concatenate(
                    [traffic_mask, gifting_mask]
                )
        return infos
