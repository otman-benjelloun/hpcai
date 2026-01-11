import pickle

import gymnasium as gym
import matplotlib.pyplot as plt
import numpy as np
from mpi4py import MPI


def run_distributed(is_training=True, render=False):
    # MPI setup
    comm = MPI.COMM_WORLD
    rank = comm.Get_rank()
    size = comm.Get_size()

    env = gym.make("Acrobot-v1", render_mode="human" if render and rank == 0 else None)

    # Hyperparameters
    learning_rate_a = 0.1
    discount_factor_g = 0.9
    epsilon = 1
    epsilon_decay_rate = 0.0005
    epsilon_min = 0.05
    divisions = 15
    sync_interval = 10  # Sync Q-tables every N episodes

    # Divide continuous observation space into discrete segments
    th1_cos = np.linspace(
        env.observation_space.low[0], env.observation_space.high[0], divisions
    )
    th1_sin = np.linspace(
        env.observation_space.low[1], env.observation_space.high[1], divisions
    )
    th2_cos = np.linspace(
        env.observation_space.low[2], env.observation_space.high[2], divisions
    )
    th2_sin = np.linspace(
        env.observation_space.low[3], env.observation_space.high[3], divisions
    )
    th1_w = np.linspace(
        env.observation_space.low[4], env.observation_space.high[4], divisions
    )
    th2_w = np.linspace(
        env.observation_space.low[5], env.observation_space.high[5], divisions
    )

    if is_training:
        # Initialize Q-table
        q = np.zeros(
            (
                len(th1_cos) + 1,
                len(th1_sin) + 1,
                len(th2_cos) + 1,
                len(th2_sin) + 1,
                len(th1_w) + 1,
                len(th2_w) + 1,
                env.action_space.n,
            )
        )
    else:
        if rank == 0:
            f = open("acrobot.pkl", "rb")
            q = pickle.load(f)
            f.close()
        else:
            q = None
        # Broadcast Q-table to all ranks
        q = comm.bcast(q, root=0)

    best_reward = -999999
    rewards_per_episode = []
    i = 0

    # Buffer for accumulating Q-table updates
    q_updates = np.zeros_like(q)
    update_counts = np.zeros_like(q)

    while True:
        state = env.reset()[0]

        # Convert to discrete state
        s_i0 = np.digitize(state[0], th1_cos)
        s_i1 = np.digitize(state[1], th1_sin)
        s_i2 = np.digitize(state[2], th2_cos)
        s_i3 = np.digitize(state[3], th2_sin)
        s_i4 = np.digitize(state[4], th1_w)
        s_i5 = np.digitize(state[5], th2_w)

        terminated = False
        rewards = 0

        # Episode loop
        while not terminated:
            if is_training and np.random.rand() < epsilon:
                action = env.action_space.sample()
            else:
                action = np.argmax(q[s_i0, s_i1, s_i2, s_i3, s_i4, s_i5, :])

            new_state, reward, terminated, _, _ = env.step(action)

            # Convert new state to discrete
            ns_i0 = np.digitize(new_state[0], th1_cos)
            ns_i1 = np.digitize(new_state[1], th1_sin)
            ns_i2 = np.digitize(new_state[2], th2_cos)
            ns_i3 = np.digitize(new_state[3], th2_sin)
            ns_i4 = np.digitize(new_state[4], th1_w)
            ns_i5 = np.digitize(new_state[5], th2_w)

            # Calculate Q-learning update
            if is_training:
                td_target = reward + discount_factor_g * np.max(
                    q[ns_i0, ns_i1, ns_i2, ns_i3, ns_i4, ns_i5, :]
                )
                td_error = td_target - q[s_i0, s_i1, s_i2, s_i3, s_i4, s_i5, action]

                # Store update locally
                q_updates[s_i0, s_i1, s_i2, s_i3, s_i4, s_i5, action] += (
                    learning_rate_a * td_error
                )
                update_counts[s_i0, s_i1, s_i2, s_i3, s_i4, s_i5, action] += 1

            state = new_state
            s_i0, s_i1, s_i2, s_i3, s_i4, s_i5 = (
                ns_i0,
                ns_i1,
                ns_i2,
                ns_i3,
                ns_i4,
                ns_i5,
            )
            rewards += reward

        rewards_per_episode.append(rewards)

        # Sync Q-tables across workers periodically
        if is_training and i % sync_interval == 0 and i > 0:
            # Apply accumulated updates
            q += q_updates

            # Average Q-tables across all workers
            comm.Allreduce(MPI.IN_PLACE, q, op=MPI.SUM)
            q /= size

            # Reset update buffers
            q_updates.fill(0)
            update_counts.fill(0)

        # Gather best rewards from all workers
        local_best = rewards if rewards > best_reward else best_reward
        global_best = comm.allreduce(local_best, op=MPI.MAX)

        if global_best > best_reward:
            best_reward = global_best

            # Save Q-table from rank 0
            if is_training and rank == 0:
                f = open("acrobot.pkl", "wb")
                pickle.dump(q, f)
                f.close()

        # Print stats
        if rank == 0 and is_training and i != 0 and i % 100 == 0:
            mean_reward = np.mean(
                rewards_per_episode[max(0, len(rewards_per_episode) - 100) :]
            )
            print(
                f"Episode: {i}, Epsilon: {epsilon:0.2f}, Best Reward: {best_reward:0.1f}, Mean Rewards {mean_reward:0.1f}"
            )

            mean_rewards = []
            for t in range(i):
                mean_rewards.append(
                    np.mean(rewards_per_episode[max(0, t - 100) : (t + 1)])
                )
            plt.plot(mean_rewards)
            plt.savefig(f"acrobot.png")

        elif not is_training and rank == 0:
            print(f"Episode: {i} Rewards: {rewards:0.1f}")

        # Check if solved
        if best_reward > env.spec.reward_threshold:
            break

        epsilon = max(epsilon - epsilon_decay_rate, epsilon_min)
        i += 1

    env.close()


if __name__ == "__main__":
    run_distributed(is_training=True, render=False)

    # run_distributed(is_training=False, render=True)
