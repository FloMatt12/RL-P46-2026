import numpy as np
import torch
import gymnasium as gym
import argparse
import os

import utils
import TD3
import OurDDPG
import DDPG


# Runs policy for X episodes and returns average reward
# A fixed seed is used for the eval environment
# new
def eval_policy(policy, env_name, seed, eval_episodes=10):
    eval_env = gym.make(env_name)
    avg_reward = 0.0

    state, _ = eval_env.reset(seed=seed + 100)
    for _ in range(eval_episodes):
        while True:
            action = policy.select_action(np.array(state))
            state, reward, terminated, truncated, _ = eval_env.step(action)
            avg_reward += reward

            if terminated or truncated:
                break

        state, _ = eval_env.reset()

    avg_reward /= eval_episodes
    eval_env.close()

    print("---------------------------------------")
    print(f"Evaluation over {eval_episodes} episodes: {avg_reward:.3f}")
    print("---------------------------------------")
    return avg_reward

if __name__ == "__main__":
	
	parser = argparse.ArgumentParser()
	parser.add_argument("--policy", default="TD3")                  # Policy name (TD3, DDPG or OurDDPG)
	parser.add_argument("--env", default="HalfCheetah-v5")          # OpenAI gymnasium environment name
	parser.add_argument("--seed", default=0, type=int)              # Sets Gym, PyTorch and Numpy seeds
	parser.add_argument("--start_timesteps", default=1e3, type=int)# Time steps initial random policy is used, correct from paper
	parser.add_argument("--eval_freq", default=5e3, type=int)       # How often (time steps) we evaluate, correct from paper
	parser.add_argument("--max_timesteps", default=1e6, type=int)   # Max time steps to run environment, correct from paper
	parser.add_argument("--expl_noise", default=0.1, type=float)    # Std of Gaussian exploration noise, correct from paper
	parser.add_argument("--batch_size", default=100, type=int)      # Batch size for both actor and critic, correct from paper
	parser.add_argument("--discount", default=0.99, type=float)     # Discount factor, correct from paper
	parser.add_argument("--tau", default=0.005, type=float)         # Target network update rate, correct from paper
	parser.add_argument("--policy_noise", default=0.2, type=float)  # Noise added to target policy during critic update, correct from paper
	parser.add_argument("--noise_clip", default=0.5, type=float)    # Range to clip target policy noise, correct from paper
	parser.add_argument("--policy_freq", default=2, type=int)       # Frequency of delayed policy updates, correct from paper
	parser.add_argument("--save_model", action="store_true")        # Save model and optimizer parameters
	parser.add_argument("--load_model", default="")                 # Model load file name, "" doesn't load, "default" uses file_name
	parser.add_argument("--torch_threads", default=1, type=int)     # new
	# new (Part 3): network size and learning rates for TD3/OurDDPG (paper: --hidden_sizes 400 300 --actor_lr 1e-3 --critic_lr 1e-3)
	parser.add_argument("--hidden_sizes", default=[256, 256], type=int, nargs=2) # Sizes of the two hidden layers (actor and critic)
	parser.add_argument("--actor_lr", default=3e-4, type=float)     # Actor learning rate
	parser.add_argument("--critic_lr", default=3e-4, type=float)    # Critic learning rate
	parser.add_argument("--no_cdq", action="store_true")           # new (Part 3): TD3 without clipped double Q-learning (target uses Q1' only)
	parser.add_argument("--results_dir", default="./results")       # new (Part 3): where the evaluation .npy is saved
	args = parser.parse_args()
	# new
	torch.set_num_threads(args.torch_threads)
	torch.set_num_interop_threads(1)

	file_name = f"{args.policy}_{args.env}_{args.seed}"
	print("---------------------------------------")
	print(f"Policy: {args.policy}, Env: {args.env}, Seed: {args.seed}")
	print("---------------------------------------")

	#if not os.path.exists("./results"):
	#	os.makedirs("./results")
	os.makedirs(args.results_dir, exist_ok=True) # new
	#if args.save_model and not os.path.exists("./models"):
	#	os.makedirs("./models")
	if args.save_model: # new
		os.makedirs("./models", exist_ok=True)
	env = gym.make(args.env)

	# Set seeds
	# new
	env.action_space.seed(args.seed) 
	torch.manual_seed(args.seed)
	np.random.seed(args.seed)
	
	state_dim = env.observation_space.shape[0]
	action_dim = env.action_space.shape[0] 
	max_action = float(env.action_space.high[0])
	# new (Part 3): the policies scale actions/noise by a single max_action, so bounds must be symmetric and equal per dimension
	assert np.allclose(env.action_space.high, max_action) and np.allclose(env.action_space.low, -max_action), \
		f"{args.env} has non-symmetric or non-uniform action bounds: low={env.action_space.low}, high={env.action_space.high}"

	kwargs = {
		"state_dim": state_dim,
		"action_dim": action_dim,
		"max_action": max_action,
		"discount": args.discount,
		"tau": args.tau,
	}
	# new (Part 3): only TD3 and OurDDPG accept these; DDPG.py keeps its fixed original architecture
	net_kwargs = {
		"hidden_sizes": tuple(args.hidden_sizes),
		"actor_lr": args.actor_lr,
		"critic_lr": args.critic_lr,
	}

	# Initialize policy
	if args.policy == "TD3":
		# Target policy smoothing is scaled wrt the action scale
		kwargs["policy_noise"] = args.policy_noise * max_action
		kwargs["noise_clip"] = args.noise_clip * max_action
		kwargs["policy_freq"] = args.policy_freq
		kwargs["clipped_double_q"] = not args.no_cdq
		policy = TD3.TD3(**kwargs, **net_kwargs)
	elif args.policy == "OurDDPG":
		policy = OurDDPG.DDPG(**kwargs, **net_kwargs)
	elif args.policy == "DDPG":
		policy = DDPG.DDPG(**kwargs)

	if args.load_model != "":
		policy_file = file_name if args.load_model == "default" else args.load_model
		policy.load(f"./models/{policy_file}")

	replay_buffer = utils.ReplayBuffer(state_dim, action_dim)
	
	# Evaluate untrained policy
	evaluations = [eval_policy(policy, args.env, args.seed)]

	state, _ = env.reset(seed=args.seed) # new
	episode_reward = 0
	episode_timesteps = 0
	episode_num = 0

	for t in range(int(args.max_timesteps)):
		
		episode_timesteps += 1

		# Select action randomly or according to policy
		if t < args.start_timesteps:
			action = env.action_space.sample()
		else:
			action = (
				policy.select_action(np.array(state))
				+ np.random.normal(0, max_action * args.expl_noise, size=action_dim)
			).clip(-max_action, max_action)

		# Perform action
		# new
		next_state, reward, terminated, truncated, _ = env.step(action)
		episode_done = terminated or truncated
		done_bool = float(terminated)

		# Store data in replay buffer
		replay_buffer.add(state, action, next_state, reward, done_bool)

		state = next_state
		episode_reward += reward

		# Train agent after collecting sufficient data
		if t >= args.start_timesteps:
			policy.train(replay_buffer, args.batch_size)

		if episode_done:
			# +1 to account for 0 indexing. +0 on ep_timesteps since it will increment +1 even if episode_done=True
			print(f"Total T: {t+1} Episode Num: {episode_num+1} Episode T: {episode_timesteps} Reward: {episode_reward:.3f}")
			# Reset environment
			state, _ = env.reset()
			episode_reward = 0
			episode_timesteps = 0
			episode_num += 1

		# Evaluate episode
		if (t + 1) % args.eval_freq == 0:
			evaluations.append(eval_policy(policy, args.env, args.seed))
			np.save(os.path.join(args.results_dir, file_name), evaluations)
			if args.save_model: policy.save(f"./models/{file_name}")
	env.close()
