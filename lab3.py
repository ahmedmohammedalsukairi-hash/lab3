"""
Monte Carlo Methods for Reinforcement Learning
Course: MSDS 684 - Reinforcement Learning
Week 3: Monte Carlo Methods Implementation

This module implements core Monte Carlo methods for learning value functions
without requiring knowledge of the environment model.
"""

import numpy as np
from collections import defaultdict
from typing import Dict, List, Tuple, Optional
import matplotlib.pyplot as plt


class MonteCarloAgent:
    """
    Base Monte Carlo Agent implementing First-Visit and Every-Visit MC methods
    for estimating value functions in RL environments.
    """
    
    def __init__(self, action_space_size: int, epsilon: float = 0.1):
        """
        Initialize Monte Carlo Agent.
        
        Args:
            action_space_size: Number of possible actions
            epsilon: Exploration probability for epsilon-greedy policy
        """
        self.action_space_size = action_space_size
        self.epsilon = epsilon
        
        # Value function: Q(s,a) estimates
        self.Q = defaultdict(lambda: np.zeros(action_space_size))
        
        # Returns tracking for each (state, action) pair
        self.returns = defaultdict(list)
        
        # Visit tracking
        self.visited = set()
        
    def generate_episode(self, env, policy, max_steps: int = 1000) -> List:
        """
        Generate one complete episode following the given policy.
        
        Args:
            env: Environment with reset() and step() methods
            policy: Function that returns action given state
            max_steps: Maximum steps per episode
            
        Returns:
            List of (state, action, reward) tuples
        """
        episode = []
        state = env.reset()
        
        for _ in range(max_steps):
            action = policy(state)
            next_state, reward, terminated, truncated = env.step(action)
            episode.append((state, action, reward))
            
            if terminated or truncated:
                break
            
            state = next_state
        
        return episode
    
    def first_visit_mc_prediction(self, episodes: List, gamma: float = 0.99):
        """
        First-Visit Monte Carlo Prediction.
        Count only the first occurrence of each state per episode.
        
        Args:
            episodes: List of episodes, each is list of (state, action, reward)
            gamma: Discount factor
        """
        for episode in episodes:
            G = 0  # Return (cumulative discounted reward)
            visited_in_episode = set()
            
            # Process episode backwards (from end to start)
            for t in range(len(episode) - 1, -1, -1):
                state, action, reward = episode[t]
                G = reward + gamma * G
                
                # Only count first visit to (state, action) in this episode
                if (state, action) not in visited_in_episode:
                    visited_in_episode.add((state, action))
                    self.returns[(state, action)].append(G)
                    self.Q[state][action] = np.mean(self.returns[(state, action)])
    
    def every_visit_mc_prediction(self, episodes: List, gamma: float = 0.99):
        """
        Every-Visit Monte Carlo Prediction.
        Count every occurrence of each state per episode.
        
        Args:
            episodes: List of episodes
            gamma: Discount factor
        """
        for episode in episodes:
            G = 0
            
            # Process episode backwards
            for t in range(len(episode) - 1, -1, -1):
                state, action, reward = episode[t]
                G = reward + gamma * G
                
                # Count every visit
                self.returns[(state, action)].append(G)
                self.Q[state][action] = np.mean(self.returns[(state, action)])
    
    def epsilon_greedy_policy(self, state) -> int:
        """
        Epsilon-greedy policy for exploration-exploitation tradeoff.
        
        Args:
            state: Current state
            
        Returns:
            Action index (0 to action_space_size - 1)
        """
        if np.random.random() < self.epsilon:
            # Explore: random action
            return np.random.randint(self.action_space_size)
        else:
            # Exploit: greedy action
            return np.argmax(self.Q[state])
    
    def soft_policy(self, state) -> int:
        """
        Epsilon-soft policy: all actions have non-zero probability.
        
        Args:
            state: Current state
            
        Returns:
            Action index
        """
        # With probability (1 - epsilon): take best action
        if np.random.random() < 1 - self.epsilon:
            return np.argmax(self.Q[state])
        else:
            # With probability epsilon: take random action
            return np.random.randint(self.action_space_size)
    
    def exploring_starts_mc_control(self, env, num_episodes: int, 
                                    gamma: float = 0.99, max_steps: int = 1000):
        """
        MC Control with Exploring Starts.
        Assumes first (state, action) pair is random.
        
        Args:
            env: Environment
            num_episodes: Number of episodes to run
            gamma: Discount factor
            max_steps: Maximum steps per episode
        """
        # Initialize with exploring starts
        for _ in range(num_episodes):
            # Random (state, action) start
            start_state = env.reset()
            start_action = np.random.randint(self.action_space_size)
            
            episode = [(start_state, start_action, 0)]  # Initial transition
            state = start_state
            
            # Execute action
            next_state, reward, terminated, truncated = env.step(start_action)
            episode[-1] = (start_state, start_action, reward)
            
            # Complete episode
            for _ in range(max_steps - 1):
                if terminated or truncated:
                    break
                    
                action = np.argmax(self.Q[next_state])
                state = next_state
                next_state, reward, terminated, truncated = env.step(action)
                episode.append((state, action, reward))
            
            # Update value function (first-visit)
            self._update_q_values_first_visit(episode, gamma)
    
    def epsilon_greedy_mc_control(self, env, num_episodes: int, 
                                  gamma: float = 0.99, max_steps: int = 1000,
                                  epsilon_decay: float = 0.995):
        """
        MC Control with Epsilon-Greedy Exploration.
        
        Args:
            env: Environment
            num_episodes: Number of episodes
            gamma: Discount factor
            max_steps: Maximum steps per episode
            epsilon_decay: Decay rate for epsilon (ε := ε * decay per episode)
        """
        for episode_num in range(num_episodes):
            # Decay epsilon over time
            self.epsilon = max(0.01, self.epsilon * epsilon_decay)
            
            episode = []
            state = env.reset()
            
            # Generate episode with epsilon-greedy policy
            for _ in range(max_steps):
                action = self.epsilon_greedy_policy(state)
                next_state, reward, terminated, truncated = env.step(action)
                episode.append((state, action, reward))
                
                if terminated or truncated:
                    break
                
                state = next_state
            
            # Update Q-values
            self._update_q_values_first_visit(episode, gamma)
    
    def _update_q_values_first_visit(self, episode: List, gamma: float):
        """
        Helper method to update Q-values using first-visit MC.
        
        Args:
            episode: List of (state, action, reward) tuples
            gamma: Discount factor
        """
        G = 0
        visited_in_episode = set()
        
        # Backward pass through episode
        for t in range(len(episode) - 1, -1, -1):
            state, action, reward = episode[t]
            G = reward + gamma * G
            
            if (state, action) not in visited_in_episode:
                visited_in_episode.add((state, action))
                self.returns[(state, action)].append(G)
                self.Q[state][action] = np.mean(self.returns[(state, action)])
    
    def get_policy(self, state) -> int:
        """Get greedy action for state."""
        return np.argmax(self.Q[state])
    
    def get_value(self, state) -> float:
        """Get value of state (max Q-value)."""
        return np.max(self.Q[state])


class BlackjackMCAgent(MonteCarloAgent):
    """
    Monte Carlo Agent specialized for Blackjack environment.
    Demonstrates practical MC control implementation.
    """
    
    def __init__(self):
        """Initialize Blackjack MC Agent (2 actions: hit, stick)."""
        super().__init__(action_space_size=2, epsilon=0.1)
    
    def play_episode(self, dealer_shows: Optional[int] = None):
        """
        Play one episode of Blackjack with exploring starts.
        
        Args:
            dealer_shows: If provided, start with this dealer card
            
        Returns:
            Episode as list of (state, action, reward)
        """
        # Simplified Blackjack environment simulation
        episode = []
        
        # Initialize game
        player_sum = np.random.randint(12, 22) if dealer_shows is None else 20
        dealer_showing = dealer_shows if dealer_shows else np.random.randint(1, 11)
        usable_ace = np.random.random() < 0.5
        
        state = (player_sum, dealer_showing, usable_ace)
        
        # Play until stick or bust
        while player_sum < 22:
            action = self.epsilon_greedy_policy(state)
            
            if action == 0:  # Stick
                reward = self._evaluate_blackjack(player_sum, dealer_showing)
                episode.append((state, action, reward))
                break
            else:  # Hit
                player_sum += np.random.randint(1, 11)
                
                if player_sum > 21 and usable_ace:
                    player_sum -= 10
                    usable_ace = False
                
                reward = 0 if player_sum <= 21 else -1
                episode.append((state, action, reward))
                
                if player_sum > 21:
                    break
                
                state = (player_sum, dealer_showing, usable_ace)
        
        return episode
    
    def _evaluate_blackjack(self, player_sum: int, dealer_sum: int) -> int:
        """Determine Blackjack outcome."""
        if player_sum > 21:
            return -1  # Bust - player loses
        if dealer_sum > 21:
            return 1   # Dealer busts - player wins
        if player_sum > dealer_sum:
            return 1   # Player wins
        elif player_sum < dealer_sum:
            return -1  # Player loses
        else:
            return 0   # Draw


class MCValueIterationAnalyzer:
    """
    Analyzes convergence and performance of MC methods.
    """
    
    def __init__(self):
        self.episode_rewards = []
        self.q_value_history = []
    
    def track_episode_performance(self, reward: float):
        """Track reward for each episode."""
        self.episode_rewards.append(reward)
    
    def compute_convergence_metrics(self, num_samples: int = 100) -> Dict:
        """
        Compute convergence statistics.
        
        Args:
            num_samples: Number of samples to average
            
        Returns:
            Dict with convergence metrics
        """
        if len(self.episode_rewards) < num_samples:
            return {}
        
        recent_avg = np.mean(self.episode_rewards[-num_samples:])
        early_avg = np.mean(self.episode_rewards[:num_samples])
        variance = np.var(self.episode_rewards[-num_samples:])
        
        return {
            'recent_average': recent_avg,
            'early_average': early_avg,
            'recent_variance': variance,
            'improvement': recent_avg - early_avg
        }
    
    def plot_convergence(self, window_size: int = 50):
        """
        Plot moving average of rewards.
        
        Args:
            window_size: Size of moving average window
        """
        if len(self.episode_rewards) == 0:
            return
        
        moving_avg = np.convolve(self.episode_rewards, 
                                np.ones(window_size)/window_size, 
                                mode='valid')
        
        plt.figure(figsize=(12, 6))
        plt.plot(self.episode_rewards, alpha=0.3, label='Episode Reward')
        plt.plot(moving_avg, label=f'{window_size}-Episode Moving Average', linewidth=2)
        plt.xlabel('Episode')
        plt.ylabel('Reward')
        plt.title('MC Learning Convergence')
        plt.legend()
        plt.grid(True)
        return plt


# Example usage and testing
if __name__ == "__main__":
    print("Monte Carlo Methods Implementation")
    print("=" * 50)
    
    # Example 1: Simple value function estimation
    print("\n1. Monte Carlo Value Function Estimation")
    print("-" * 50)
    
    agent = MonteCarloAgent(action_space_size=4, epsilon=0.1)
    
    # Simulate episodes (would normally come from environment)
    sample_episode = [
        (0, 0, 1),
        (1, 1, 1),
        (2, 0, 1),
        (3, 3, 10)
    ]
    
    sample_episodes = [sample_episode] * 100
    agent.first_visit_mc_prediction(sample_episodes, gamma=0.99)
    
    print("Value estimates after first-visit MC:")
    for state in range(4):
        print(f"  State {state}: {agent.Q[state]}")
    
    # Example 2: Convergence analysis
    print("\n2. Convergence Analysis")
    print("-" * 50)
    
    analyzer = MCValueIterationAnalyzer()
    sample_rewards = [np.random.normal(5, 2) for _ in range(100)]
    
    for reward in sample_rewards:
        analyzer.track_episode_performance(reward)
    
    metrics = analyzer.compute_convergence_metrics()
    print(f"Recent Average Reward: {metrics.get('recent_average', 0):.2f}")
    print(f"Variance: {metrics.get('recent_variance', 0):.2f}")
    
    # Example 3: Epsilon-greedy policy
    print("\n3. Epsilon-Greedy Policy Demonstration")
    print("-" * 50)
    
    exploration_count = 0
    for _ in range(1000):
        if agent.epsilon_greedy_policy(0) < 0.5:  # Assuming random gives < 0.5
            exploration_count += 1
    
    print(f"Exploration rate: {exploration_count/1000:.1%}")
    print(f"Expected exploration rate: {agent.epsilon:.1%}")
    
    print("\n" + "=" * 50)
    print("Monte Carlo Methods Implementation Complete!")